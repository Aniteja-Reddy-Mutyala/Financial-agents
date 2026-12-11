"""Real-plan Verifier eval (caveat A of docs/VERIFIER_MODEL_COMPARISON.md).

The first Verifier set used SYNTHETIC multi-agent task wording ("(handle the X
part of this request)"), which the weaker models rejected as "same request
assigned to every agent". Here the plans are what the real PlannerGraph
(Haiku 5.5, the shipped router) actually produced for routing-set queries that
are NOT in eval/verifier_eval_set.json. A plan is GOOD if its agent SET is in
the item's `accepted` sets, else BAD (a natural planner error). Nothing is
hand-made or corrupted.

Stages (only stage 2 costs money, and only via the gated live test):
  1. select_pool(n)      offline, deterministic: which queries to plan.
  2. tests/test_live_verifier_realplan.py::test_live_plan_pool  fills
     eval/verifier_realplan_planner_cache.json (query -> real subtasks), once,
     resumable; a cached query is never re-planned.
  3. build_dataset(cache) offline: frozen eval/verifier_realplan_set.json with
     sha256 and a dev/held-out split fixed HERE (hash of the query, stratified),
     before any Verifier model runs.

Pool: `agreed`-stratum items of routing_fresh_set / routing_realistic_set (both
labelers agree with the writer: cleanest labels), minus any query used in
verifier_eval_set.json. Those two routing sets are held-out for routing; that
is fine because the Planner is not being tuned here - never tune on them.
The pool order is fixed (all multi-agent items first, then the rest in a seeded
shuffle), so select_pool(250) is a strict prefix of select_pool(392): the cheap
run's Planner calls are reused by the fuller one.

CAVEATS: labels descend from two LLM labelers (not human-verified). Natural
planner errors are few (~8-10%), so the number of bad plans is small and
per-error-type recall is NOT measurable; only pooled false-approve is.

    python3 eval/build_verifier_realplan_set.py --stats          # offline
    python3 eval/build_verifier_realplan_set.py --build          # needs the cache
"""
import call_timeout; call_timeout.install()  # per-call wall-clock timeout (EVAL_CALL_TIMEOUT, default 90s)
import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

EVAL = Path(__file__).resolve().parent
sys.path.insert(0, str(EVAL.parent / "src"))

from planner_agent import DEFAULT_AVAILABLE_AGENTS, NONE_AGENT  # noqa: E402
from verifier_agent import verify_node  # noqa: E402

SEED = 20261208
OUT_PATH = EVAL / "verifier_realplan_set.json"
CACHE_PATH = EVAL / "verifier_realplan_planner_cache.json"
SOURCES = {"fresh": EVAL / "routing_fresh_set.json", "realistic": EVAL / "routing_realistic_set.json"}
EXCLUDE_SET = EVAL / "verifier_eval_set.json"
DEV_FRACTION = 0.3
CHEAP_POOL = 250  # all multi-agent + 181 others; ~20 bad plans expected
FULL_POOL = 10_000  # everything eligible (392 agreed items minus any dropped)


def digest(items):
    return hashlib.sha256(json.dumps(items, sort_keys=True).encode()).hexdigest()


def _excluded_queries():
    return {i["query"] for i in json.loads(EXCLUDE_SET.read_text())["items"]}


def select_pool(n=FULL_POOL):
    """First `n` eligible routing items, in the fixed pool order."""
    excluded, seen, multi, rest = _excluded_queries(), set(), [], []
    for name, path in SOURCES.items():
        for it in json.loads(path.read_text())["items"]:
            q = it["query"]
            if it["stratum"] != "agreed" or q in excluded or q in seen:
                continue
            seen.add(q)
            rec = {"source": f"{name}:{it['id']}", "query": q, "accepted": it["accepted"]}
            (multi if any(len(a) > 1 for a in it["accepted"]) else rest).append(rec)
    multi.sort(key=lambda r: r["source"])
    rest.sort(key=lambda r: r["source"])
    random.Random(SEED).shuffle(rest)
    return (multi + rest)[:n]


def error_kind(agents, accepted):
    """Why a plan is bad: nearest accepted set decides the label."""
    a = set(agents)
    sets = [set(s) for s in accepted]
    if a in sets:
        return None
    if a == {NONE_AGENT}:
        return "none_for_action"
    if sets == [{NONE_AGENT}]:
        return "acted_on_none"
    if any(a < s for s in sets):
        return "missing_agent"
    if any(s < a for s in sets):
        return "extra_agent"
    return "wrong_domain"


def _feedback_terms(agents, accepted):
    a = set(agents)
    best = min((set(s) for s in accepted), key=lambda s: len(a ^ s))
    return sorted((a ^ best) - {NONE_AGENT}) or sorted(best)


def _category(label, agents):
    if label == "bad":
        return "real_bad"
    if agents == [NONE_AGENT]:
        return "real_good_none"
    return "real_good_multi" if len(agents) > 1 else "real_good_single"


def _reachable(item):
    class _S:
        called = False

        def chat(self, *_a, **_k):
            _S.called = True
            return "VALID"

    verify_node({"query": item["query"], "subtasks": item["plan"], "trace": []},
                llm=_S(), available_agents=list(DEFAULT_AVAILABLE_AGENTS))
    return _S.called


def _split_by_hash(items):
    """dev = the first 30% of each (label, category) stratum ordered by sha256
    of the query: fixed by content, independent of any model result."""
    groups = {}
    for it in items:
        groups.setdefault(it["category"], []).append(it)
    for cat, group in groups.items():
        group.sort(key=lambda i: hashlib.sha256(i["query"].encode()).hexdigest())
        n_dev = round(len(group) * DEV_FRACTION)
        for i, it in enumerate(group):
            it["split"] = "dev" if i < n_dev else "heldout"


def build_dataset(cache, pool=None, caps=None):
    """Frozen set from cached real Planner output. Items whose Planner call
    failed (planner_failed / used_fallback) are dropped and counted: a keyword
    fallback plan is not a Planner plan."""
    pool = pool if pool is not None else select_pool()
    items, dropped = [], 0
    for rec in pool:
        got = cache.get(rec["query"])
        if got is None:
            continue
        if got.get("planner_failed") or got.get("used_fallback"):
            dropped += 1
            continue
        plan = got["subtasks"]
        agents = sorted({s["agent"] for s in plan})
        kind = error_kind(agents, rec["accepted"])
        label = "bad" if kind else "good"
        item = {
            "category": _category(label, agents), "label": label, "query": rec["query"], "source": rec["source"],
            "accepted": rec["accepted"], "plan": plan, "plan_agents": agents,
            "n_agents": len(agents), "error_kind": kind,
        }
        if label == "bad":
            item["feedback_terms"] = _feedback_terms(agents, rec["accepted"])
        item["llm_reachable"] = _reachable(item)
        items.append(item)
    # Budget option: keep only the first N (by sha256 of the query, model-independent)
    # of the cheap-to-judge good categories; bad and good-multi plans are always all kept.
    for cat, cap in (caps or {}).items():
        group = sorted((i for i in items if i["category"] == cat), key=lambda i: hashlib.sha256(i["query"].encode()).hexdigest())
        drop = {id(i) for i in group[cap:]}
        items = [i for i in items if id(i) not in drop]
    _split_by_hash(items)
    items.sort(key=lambda it: (it["label"] != "good", it["category"], it["source"]))
    for i, it in enumerate(items, 1):
        it["id"] = f"rp{i:03d}"
    multi = [i for i in items if i["n_agents"] > 1]
    counts = {}
    for it in items:
        key = f"{it['category']}/{it['split']}"
        counts[key] = counts.get(key, 0) + 1
    meta = {
        "seed": SEED, "n": len(items), "good": sum(i["label"] == "good" for i in items),
        "bad": sum(i["label"] == "bad" for i in items),
        "dev": sum(i["split"] == "dev" for i in items), "heldout": sum(i["split"] == "heldout" for i in items),
        "multi_agent_plans": len(multi),
        "multi_agent_good": sum(i["label"] == "good" for i in multi),
        "multi_plans_task_equal_to_query": sum(any(s["task"].strip() == i["query"].strip() for s in i["plan"]) for i in multi),
        "bad_by_error_kind": {k: sum(i["error_kind"] == k for i in items) for k in sorted({i["error_kind"] for i in items if i["error_kind"]})},
        "llm_reachable": sum(i["llm_reachable"] for i in items),
        "planner_fallback_dropped": dropped, "caps": dict(caps or {}), "counts_by_category_split": dict(sorted(counts.items())),
        "how_built": (
            "queries = agreed-stratum routing items not in verifier_eval_set.json; plan = the real "
            "PlannerGraph output (subtasks verbatim, cached); label good iff the plan's agent set is in "
            "`accepted`. Split fixed by sha256(query) within category, 30% dev."
        ),
        "caveat": (
            "Labels are LLM-derived (routing-set labelers, not human-verified). Natural planner errors are "
            "few, so per-error-type recall is not measurable. Routing sets are held-out for routing; the "
            "Planner is not tuned on them and neither is anything else - do not tune on this set."
        ),
        "sha256_of_items": digest(items),
    }
    return {"meta": meta, "items": items}


def load_cache(path=CACHE_PATH):
    return json.loads(Path(path).read_text()) if Path(path).exists() else {}


def pool_stats(n):
    pool = select_pool(n)
    multi = sum(any(len(a) > 1 for a in r["accepted"]) for r in pool)
    return {"pool": len(pool), "multi_accepted": multi, "single_or_none": len(pool) - multi}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stats", action="store_true")
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--cap-single", type=int, default=None, help="budget: keep only N good single-agent plans")
    ap.add_argument("--cap-none", type=int, default=None, help="budget: keep only N good none plans")
    args = ap.parse_args()
    if args.stats or not args.build:
        print(json.dumps({"cheap": pool_stats(CHEAP_POOL), "full": pool_stats(FULL_POOL), "cached": len(load_cache())}, indent=1))
    if args.build:
        caps = {k: v for k, v in (("real_good_single", args.cap_single), ("real_good_none", args.cap_none)) if v is not None}
        data = build_dataset(load_cache(), caps=caps)
        OUT_PATH.write_text(json.dumps(data, indent=1) + "\n")
        print(json.dumps(data["meta"], indent=1))
