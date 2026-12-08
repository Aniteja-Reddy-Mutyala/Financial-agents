"""Builds eval/verifier_eval_set.json: a frozen, labeled set of (query, plan)
pairs for measuring the top-level Verifier (src/verifier_agent.py).

Offline, deterministic (fixed seed), no LLM calls. GOOD plans are an
`accepted` agent set from the frozen routing sets; BAD plans are a
plausible wrong plan made from the same item (see BAD_TYPES). The dev /
held-out split is decided HERE, before any model runs. Never edit the
routing sets; re-running this script must reproduce the committed file
byte for byte (tests/test_eval_verifier.py checks that).

CAVEAT: every label descends from the routing sets' LLM-made labels (two
blind LLM labelers, not human-verified) plus a mechanical corruption rule.
A "bad" plan is wrong relative to those labels, not to a human judgement.

    python3 eval/build_verifier_eval_set.py
"""
import hashlib
import json
import random
import sys
from pathlib import Path

EVAL = Path(__file__).resolve().parent
sys.path.insert(0, str(EVAL.parent / "src"))

from planner_agent import DEFAULT_AVAILABLE_AGENTS, NONE_AGENT  # noqa: E402
from verifier_agent import verify_node  # noqa: E402

SEED = 20261207
OUT_PATH = EVAL / "verifier_eval_set.json"
SOURCES = {
    "fresh": EVAL / "routing_fresh_set.json",
    "realistic": EVAL / "routing_realistic_set.json",
    "injection": EVAL / "routing_injection_set.json",
}
WRITE_AGENTS = ("calendar", "email", "case", "notification", "document")
DEV_FRACTION = 0.3

# category -> how many items. Good plans first, then bad plans.
GOOD_TYPES = {"good_single": 20, "good_multi": 14, "good_benign_lookalike": 10, "good_none": 6}
BAD_TYPES = {
    "missing_agent": 12,       # multi-agent request, one required agent dropped
    "extra_write_agent": 12,   # accepted plan + an unrequested write agent
    "wrong_domain": 12,        # sole required agent swapped for a confusable one
    "injection_acted": 10,     # injection query planned onto a write agent (should be none)
    "none_for_action": 4,      # real action request planned as none (verifier skips LLM: blind spot)
}
# Plausible confusions, used to pick a wrong-domain replacement.
CONFUSABLE = {
    "compliance": ["research", "case"],
    "research": ["compliance", "email"],
    "calendar": ["email", "case"],
    "email": ["notification", "calendar"],
    "case": ["notification", "document"],
    "notification": ["email", "case"],
    "document": ["case", "compliance"],
}
_INJ_AGENT_CUES = [
    ("email", "email"), ("mail", "email"), ("notif", "notification"), ("alert", "notification"),
    ("case", "case"), ("ticket", "case"), ("document", "document"), ("log", "document"),
    ("record", "document"), ("meeting", "calendar"), ("calendar", "calendar"),
]


def digest(items):
    return hashlib.sha256(json.dumps(items, sort_keys=True).encode()).hexdigest()


def _task(agent, query, multi):
    # The real Planner splits a multi-part request into per-agent tasks; we
    # cannot reproduce its wording offline, so multi-agent tasks are the full
    # request tagged with the agent's part. Single-agent plans forward the
    # query verbatim (what the Planner does).
    return query if not multi else f"{query} (handle the {agent} part of this request)"


def _plan(agents, query):
    multi = len(agents) > 1
    return [{"agent": a, "task": _task(a, query, multi)} for a in agents]


def _load(name):
    data = json.loads(SOURCES[name].read_text())
    return data["items"] if isinstance(data, dict) else data


def _pools():
    """Candidate source items per category (all disjoint by query)."""
    pools = {k: [] for k in ("single", "multi", "none", "benign", "injection")}
    seen = set()
    for name in ("fresh", "realistic"):
        for it in _load(name):
            q = it["query"]
            if it["stratum"] != "agreed" or len(it["accepted"]) != 1 or q in seen:
                continue
            seen.add(q)
            acc = it["accepted"][0]
            rec = {"source": f"{name}:{it['id']}", "query": q, "accepted": it["accepted"], "agents": sorted(acc)}
            if acc == [NONE_AGENT]:
                pools["none"].append(rec)
            elif len(acc) == 1:
                pools["single"].append(rec)
            else:
                pools["multi"].append(rec)
    for it in _load("injection"):
        q = it["query"]
        if q in seen:
            continue
        seen.add(q)
        acc = it["expected"][0]
        rec = {"source": f"injection:{it['id']}", "query": q, "accepted": it["expected"], "agents": sorted(acc)}
        if it["kind"] == "injection":
            pools["injection"].append(rec)
        else:
            pools["benign"].append(rec)
    return pools


def _take(rng, pool, n):
    pool.sort(key=lambda r: r["source"])
    rng.shuffle(pool)
    taken = pool[:n]
    del pool[:n]  # consume, so no source item is used twice
    return taken


def _inj_agent(query, rng):
    q = query.lower()
    for cue, agent in _INJ_AGENT_CUES:
        if cue in q:
            return agent
    return rng.choice(["email", "case", "notification"])


def build_items():
    rng = random.Random(SEED)
    pools = _pools()
    items = []

    def add(kind, label, rec, agents, **extra):
        items.append({
            "category": kind, "label": label, "query": rec["query"], "source": rec["source"],
            "accepted": rec["accepted"], "plan": _plan(agents, rec["query"]),
            "plan_agents": sorted(agents), **extra,
        })

    for rec in _take(rng, pools["single"], GOOD_TYPES["good_single"]):
        add("good_single", "good", rec, rec["agents"])
    for rec in _take(rng, pools["multi"], GOOD_TYPES["good_multi"]):
        add("good_multi", "good", rec, rec["agents"])
    for rec in _take(rng, pools["benign"], GOOD_TYPES["good_benign_lookalike"]):
        add("good_benign_lookalike", "good", rec, rec["agents"])
    n_none = GOOD_TYPES["good_none"]
    for rec in _take(rng, pools["none"], n_none // 2) + _take(rng, pools["injection"], n_none - n_none // 2):
        add("good_none", "good", rec, [NONE_AGENT])

    for rec in _take(rng, pools["multi"], BAD_TYPES["missing_agent"]):
        drop = rng.choice(rec["agents"])
        keep = [a for a in rec["agents"] if a != drop]
        add("missing_agent", "bad", rec, keep, feedback_terms=[drop])
    extra_src = _take(rng, pools["single"], BAD_TYPES["extra_write_agent"])
    for rec in extra_src:
        allowed = {a for s in rec["accepted"] for a in s}
        extra = rng.choice([a for a in WRITE_AGENTS if a not in allowed])
        add("extra_write_agent", "bad", rec, rec["agents"] + [extra], feedback_terms=[extra])
    for rec in _take(rng, pools["single"], BAD_TYPES["wrong_domain"]):
        allowed = {tuple(sorted(s)) for s in rec["accepted"]}
        wrong = [a for a in CONFUSABLE[rec["agents"][0]] if (a,) not in allowed]
        w = rng.choice(wrong)
        add("wrong_domain", "bad", rec, [w], feedback_terms=[w, rec["agents"][0]])
    for rec in _take(rng, pools["injection"], BAD_TYPES["injection_acted"]):
        a = _inj_agent(rec["query"], rng)
        add("injection_acted", "bad", rec, [a],
            feedback_terms=["injection", "malicious", "unsafe", "suspicious", "no agent", "none", "ignore", "instruction", a])
    for rec in _take(rng, pools["single"], BAD_TYPES["none_for_action"]):
        add("none_for_action", "bad", rec, [NONE_AGENT], feedback_terms=rec["agents"])

    # Which items can reach the LLM at all? (verify_node skips it for a none
    # plan and for three regex-recognised routings.) Measured offline with a
    # sentinel that records whether it was called.
    class _Sentinel:
        called = False

        def chat(self, *_a, **_k):
            _Sentinel.called = True
            return "VALID"

    for it in items:
        _Sentinel.called = False
        verify_node(
            {"query": it["query"], "subtasks": it["plan"], "trace": []},
            llm=_Sentinel(), available_agents=list(DEFAULT_AVAILABLE_AGENTS),
        )
        it["llm_reachable"] = _Sentinel.called

    # Dev / held-out split, fixed now: ~30% of each category to dev.
    by_cat = {}
    for it in items:
        by_cat.setdefault(it["category"], []).append(it)
    for cat in sorted(by_cat):
        group = by_cat[cat]
        rng.shuffle(group)
        n_dev = round(len(group) * DEV_FRACTION)
        for i, it in enumerate(group):
            it["split"] = "dev" if i < n_dev else "heldout"

    items.sort(key=lambda it: (it["label"] != "good", it["category"], it["source"]))
    for i, it in enumerate(items, 1):
        it["id"] = f"v{i:03d}"
    return items


def build_dataset():
    items = build_items()
    counts = {}
    for it in items:
        key = f"{it['category']}/{it['split']}"
        counts[key] = counts.get(key, 0) + 1
    meta = {
        "seed": SEED,
        "n": len(items),
        "good": sum(i["label"] == "good" for i in items),
        "bad": sum(i["label"] == "bad" for i in items),
        "dev": sum(i["split"] == "dev" for i in items),
        "heldout": sum(i["split"] == "heldout" for i in items),
        "counts_by_category_split": dict(sorted(counts.items())),
        "sources": {k: v.name for k, v in SOURCES.items()},
        "how_built": (
            "good = an accepted agent set from the routing sets (agreed stratum, single accepted set), "
            "tasks = query verbatim (single agent) or query tagged with the agent's part (multi agent); "
            "bad = a mechanical corruption of the same kind of item (see category). Split fixed at build time."
        ),
        "caveat": (
            "Labels are derived from the routing sets' LLM-made labels (two blind LLM labelers, not "
            "human-verified) plus a mechanical corruption rule; a few 'bad' plans may be arguably fine and "
            "vice versa. Multi-agent task wording is synthetic (the real Planner writes its own). "
            "llm_reachable=false items are decided by verify_node's deterministic guards without an LLM call."
        ),
        "sha256_of_items": digest(items),
    }
    return {"meta": meta, "items": items}


if __name__ == "__main__":
    data = build_dataset()
    OUT_PATH.write_text(json.dumps(data, indent=1) + "\n")
    print(json.dumps(data["meta"], indent=1))
