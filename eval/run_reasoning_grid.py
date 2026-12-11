"""Planner x Verifier reasoning-level grid by factorial replay (billed; Haiku 5.5).

Instead of 9 full pipeline runs, each distinct call is made once and cached in
eval/reasoning_grid_cache.json, then the 9 (planner level, verifier level)
combinations are computed offline from the cache:

  plan   : PlannerGraph at each level on the frozen 120-query sample (fresh, current code)
  judge  : VerifierGraph at each level on every DISTINCT (query, plan) across planner levels
  retry  : the real orchestrator loop (orchestrator_agent.route_after_verify /
           route_after_give_up): a rejected plan is re-planned with the verifier's
           feedback at the same planner level and re-verified at the same
           verifier level, up to MAX_PLAN_RETRIES (2), then dispatched anyway
           (fail open) or clarified (none / fallback plan). All calls cached.
  analyze: tables, Wilson CIs, paired comparisons, latency, cost

Pipeline per query is the production loop (no approximation); a clarify
outcome counts as correct only for a correct none plan. Verifier fail-open on an LLM outage is detected
(recorder.failed) and retried, never counted as an approval.

Usage (from repo root, env sourced, LANGFUSE_* unset, ANTHROPIC_API_KEY set):
  LIVE_SPEND_CAP_USD=0.4 python3 eval/run_reasoning_grid.py plan|judge|retry
  python3 eval/run_reasoning_grid.py analyze   # free
The spend cap counts everything already in the cache plus this run.
"""
import call_timeout; call_timeout.install()  # per-call wall-clock timeout (EVAL_CALL_TIMEOUT, default 90s)
import json
import math
import os
import statistics
import sys
import time
from pathlib import Path

EVAL = Path(__file__).resolve().parent
ROOT = EVAL.parent
CACHE_PATH = EVAL / "reasoning_grid_cache.json"
SET_PATH = EVAL / "routing_fresh_set.json"
SAMPLE_PATH = EVAL / "routing_fresh_sample120.json"
LEVELS = ("off", "low", "medium")
PRICE_IN, PRICE_OUT = 0.10, 0.50
INFRA_RETRIES = 3


class SpendCapReached(Exception):
    pass


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (round(max(0.0, c - h), 4), round(min(1.0, c + h), 4))


def pct(values, q):
    v = sorted(values)
    return v[min(len(v) - 1, max(0, math.ceil(q * len(v)) - 1))] if v else None


def sign_test_p(b, c):
    """Two-sided exact sign test on the discordant pairs (b, c)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2**n
    return round(min(1.0, 2 * tail), 4)


def plan_key(query, subtasks):
    return json.dumps([query, subtasks], sort_keys=True)


def call_cost(usage):
    from anthropic_llm import cost_usd

    return cost_usd(usage, PRICE_IN, PRICE_OUT, read_multiplier=0.1)


def load_items():
    import hashlib

    data = json.loads(SET_PATH.read_text())
    sample = json.loads(SAMPLE_PATH.read_text())
    digest = hashlib.sha256(json.dumps(data["items"], sort_keys=True).encode()).hexdigest()
    assert digest == sample["meta"]["source_sha256_of_items"], "sample was drawn from a different set"
    ids = set(sample["ids"])
    return [x for x in data["items"] if x["id"] in ids]


def load_cache(path=CACHE_PATH):
    if Path(path).exists():
        return json.loads(Path(path).read_text())
    return {"plans": {}, "verdicts": {}, "retries": {}}


def save_cache(cache, path=CACHE_PATH):
    Path(path).write_text(json.dumps(cache, indent=1))


def cache_spend(cache):
    total = 0.0
    for group in ("plans", "verdicts", "retries"):
        for entries in cache[group].values():
            for e in (entries.values() if isinstance(entries, dict) else entries):
                total += e.get("cost", 0.0)
    return total


class Timed:
    """Wraps an LLM's .chat(): wall time, failure flag, call count."""

    def __init__(self, llm):
        self.llm = llm
        self.model_id = getattr(llm, "model_id", "unknown")
        self.failed = False
        self.calls = 0

    def chat(self, *a, **k):
        self.failed = False
        self.calls += 1
        try:
            return self.llm.chat(*a, **k)
        except Exception:
            self.failed = True
            raise


def _measure(timed, fn):
    """Run fn() with infra retries; return (result, seconds, usage delta, llm calls) or None."""
    usage_obj = timed.llm.usage_totals
    for attempt in range(INFRA_RETRIES):
        before = dict(usage_obj)
        calls0 = timed.calls
        t0 = time.perf_counter()
        out = fn()
        sec = time.perf_counter() - t0
        if not timed.failed:
            usage = {k: usage_obj[k] - before.get(k, 0) for k in usage_obj}
            return out, round(sec, 3), usage, timed.calls - calls0
        time.sleep(5 * (attempt + 1))
    return None


def _check_cap(cache, cap, extra):
    if cap and cache_spend(cache) + extra >= cap:
        raise SpendCapReached(f"spend cap {cap} reached")


def run_plan(items, make_planner_llm, cache, cap=0.0, levels=LEVELS, save=lambda c: None):
    from planner_agent import PlannerGraph

    for level in levels:
        timed = Timed(make_planner_llm(level))
        planner = PlannerGraph(llm=timed)
        store = cache["plans"].setdefault(level, {})
        for q in items:
            if q["id"] in store:
                continue
            _check_cap(cache, cap, 0)
            m = _measure(timed, lambda: planner.handle(q["query"]))
            if m is None:
                store[q["id"]] = {"infra_fail": True, "cost": 0.0}
                continue
            res, sec, usage, _ = m
            agents = {t["agent"] for t in res.subtasks}
            store[q["id"]] = {
                "subtasks": res.subtasks, "latency_s": sec, "usage": usage, "cost": call_cost(usage),
                "correct": agents in [set(a) for a in q["accepted"]], "infra_fail": False,
            }
        save(cache)


def run_judge(items, make_verifier_llm, cache, cap=0.0, levels=LEVELS, save=lambda c: None):
    from verifier_agent import VerifierGraph

    by_id = {q["id"]: q for q in items}
    distinct = {}
    for plevel, store in cache["plans"].items():
        for qid, e in store.items():
            if not e.get("infra_fail"):
                distinct.setdefault(plan_key(by_id[qid]["query"], e["subtasks"]), (qid, e["subtasks"]))
    for level in levels:
        timed = Timed(make_verifier_llm(level))
        verifier = VerifierGraph(llm=timed)
        store = cache["verdicts"].setdefault(level, {})
        for key, (qid, subtasks) in distinct.items():
            if key in store:
                continue
            _check_cap(cache, cap, 0)
            m = _measure(timed, lambda: verifier.handle(by_id[qid]["query"], subtasks))
            if m is None:
                store[key] = {"infra_fail": True, "cost": 0.0}
                continue
            res, sec, usage, llm_calls = m
            store[key] = {
                "valid": bool(res.valid), "feedback": res.feedback, "latency_s": sec, "usage": usage,
                "cost": call_cost(usage), "llm_calls": llm_calls, "infra_fail": False,
            }
        save(cache)


def retry_key(query, feedback, attempt=1):
    return json.dumps([query, feedback, attempt], sort_keys=True)


class _Miss(Exception):
    """A needed cached call is absent (analysis never calls the LLM)."""


def walk(q, pl, vl, fetch_plan, fetch_verdict, max_retries=None):
    """The real orchestrator loop for one query, using orchestrator_agent's own
    route_after_verify / route_after_give_up (so the retry cap, the none-plan
    clarify path and the fallback-clarify path are the production code):
    plan -> verify -> (dispatch | clarify | retry -> plan(feedback) -> verify ...
    | give_up -> dispatch or clarify). Returns the per-query row.
    fetch_plan(pl, q, feedback, attempt) / fetch_verdict(vl, q, subtasks) return a cached
    entry (or make the call) and raise _Miss when unavailable."""
    from orchestrator_agent import route_after_give_up, route_after_verify

    state = {"retry_count": 0}
    feedback = ""
    lat = cost = 0.0
    first = None
    while True:
        p = fetch_plan(pl, q, feedback, state["retry_count"])
        v = fetch_verdict(vl, q, p["subtasks"])
        first = first or p
        lat += p["latency_s"] + v["latency_s"]
        cost += p["cost"] + v["cost"]
        state.update(
            subtasks=p["subtasks"], valid=v["valid"], verifier_feedback=v["feedback"],
            used_fallback=p.get("used_fallback", False),
        )
        route = route_after_verify(state)
        if route == "retry":
            state["retry_count"] += 1
            feedback = v["feedback"]
            continue
        if route == "give_up":
            route = route_after_give_up(state)
        break
    agents = {t["agent"] for t in p["subtasks"]}
    ok = p["correct"] and route == "dispatch" or (route == "clarify" and p["correct"] and agents == {"none"})
    return {
        "id": q["id"], "plan_ok": first["correct"], "valid": None, "first_valid": None,
        "final_ok": bool(ok), "route": route, "retries": state["retry_count"],
        "latency_s": lat, "cost": cost,
    }


def _first_verdicts(items, cache, pl, vl):
    out = {}
    for q in items:
        p = cache["plans"].get(pl, {}).get(q["id"])
        if p and not p.get("infra_fail"):
            v = cache["verdicts"].get(vl, {}).get(plan_key(q["query"], p["subtasks"]))
            if v and not v.get("infra_fail"):
                out[q["id"]] = (p, v)
    return out


def cached_fetchers(cache):
    def fetch_plan(pl, q, feedback, attempt):
        if not attempt:
            e = cache["plans"].get(pl, {}).get(q["id"])
        else:
            e = cache["retries"].get(pl, {}).get(retry_key(q["query"], feedback, attempt))
            if e is not None and "subtasks" not in e:
                e = None  # stale entry from the one-retry version
        if not e or e.get("infra_fail"):
            raise _Miss
        return e

    def fetch_verdict(vl, q, subtasks):
        e = cache["verdicts"].get(vl, {}).get(plan_key(q["query"], subtasks))
        if not e or e.get("infra_fail"):
            raise _Miss
        return e

    return fetch_plan, fetch_verdict


def run_retry(items, make_planner_llm, make_verifier_llm, cache, cap=0.0, save=lambda c: None):
    """Fill every call the full orchestrator loop needs for all 9 combinations
    (retry plans + re-verifications), then save. Reuses cached first plans and
    first-pass verdicts; only misses are billed."""
    from planner_agent import PlannerGraph
    from verifier_agent import VerifierGraph

    timed_p, planners, timed_v, verifiers = {}, {}, {}, {}

    def planner_for(pl):
        if pl not in planners:
            timed_p[pl] = Timed(make_planner_llm(pl))
            planners[pl] = PlannerGraph(llm=timed_p[pl])
        return timed_p[pl], planners[pl]

    def verifier_for(vl):
        if vl not in verifiers:
            timed_v[vl] = Timed(make_verifier_llm(vl))
            verifiers[vl] = VerifierGraph(llm=timed_v[vl])
        return timed_v[vl], verifiers[vl]

    def fetch_plan(pl, q, feedback, attempt):
        store = cache["retries" if attempt else "plans"].setdefault(pl, {})
        key = retry_key(q["query"], feedback, attempt) if attempt else q["id"]
        e = store.get(key)
        if e is not None and "subtasks" in e and not e.get("infra_fail"):
            return e
        _check_cap(cache, cap, 0)
        timed, planner = planner_for(pl)
        m = _measure(timed, lambda: planner.handle(q["query"], feedback=feedback))
        if m is None:
            store[key] = {"infra_fail": True, "cost": 0.0}
            raise _Miss
        res, sec, usage, _ = m
        agents = {t["agent"] for t in res.subtasks}
        store[key] = {
            "subtasks": res.subtasks, "used_fallback": bool(getattr(res, "used_fallback", False)),
            "latency_s": sec, "usage": usage, "cost": call_cost(usage),
            "correct": agents in [set(a) for a in q["accepted"]], "infra_fail": False,
        }
        return store[key]

    def fetch_verdict(vl, q, subtasks):
        store = cache["verdicts"].setdefault(vl, {})
        key = plan_key(q["query"], subtasks)
        e = store.get(key)
        if e is not None and not e.get("infra_fail"):
            return e
        _check_cap(cache, cap, 0)
        timed, verifier = verifier_for(vl)
        m = _measure(timed, lambda: verifier.handle(q["query"], subtasks))
        if m is None:
            store[key] = {"infra_fail": True, "cost": 0.0}
            raise _Miss
        res, sec, usage, llm_calls = m
        store[key] = {
            "valid": bool(res.valid), "feedback": res.feedback, "latency_s": sec, "usage": usage,
            "cost": call_cost(usage), "llm_calls": llm_calls, "infra_fail": False,
        }
        return store[key]

    for pl in LEVELS:
        for vl in LEVELS:
            for q in items:
                try:
                    walk(q, pl, vl, fetch_plan, fetch_verdict)
                except _Miss:
                    pass
        save(cache)


def combo_rows(items, cache):
    """Per-query outcome rows for every (planner level, verifier level),
    walked through the real loop from cached calls only."""
    fp, fv = cached_fetchers(cache)
    out = {}
    for pl in LEVELS:
        for vl in LEVELS:
            rows = []
            for q in items:
                try:
                    r = walk(q, pl, vl, fp, fv)
                except _Miss:
                    continue
                p, v = cache["plans"][pl][q["id"]], cache["verdicts"][vl][plan_key(q["query"], cache["plans"][pl][q["id"]]["subtasks"])]
                r["valid"] = v["valid"]  # first-pass verdict (for verifier accuracy)
                rows.append(r)
            out[(pl, vl)] = rows
    return out


def summarize(rows):
    n = len(rows)
    good = [r for r in rows if r["plan_ok"]]
    bad = [r for r in rows if not r["plan_ok"]]
    ver_ok = sum((r["valid"] if r["plan_ok"] else not r["valid"]) for r in rows)
    fa = sum(r["valid"] for r in bad)
    fr = sum(not r["valid"] for r in good)
    final = sum(r["final_ok"] for r in rows)
    lats = [r["latency_s"] for r in rows]
    cost = sum(r["cost"] for r in rows)
    return {
        "n": n,
        "planner_acc": (sum(r["plan_ok"] for r in rows), n, wilson(sum(r["plan_ok"] for r in rows), n)),
        "verifier_acc": (ver_ok, n, wilson(ver_ok, n)),
        "false_approve": (fa, len(bad), wilson(fa, len(bad))),
        "false_reject": (fr, len(good), wilson(fr, len(good))),
        "final_correct": (final, n, wilson(final, n)),
        "latency_p50": round(statistics.median(lats), 3) if lats else None,
        "latency_p90": round(pct(lats, 0.9), 3) if lats else None,
        "retries": sum(r["retries"] for r in rows),
        "queries_retried": sum(r["retries"] > 0 for r in rows),
        "gave_up_or_clarified": sum(r["route"] != "dispatch" for r in rows),
        "cost": round(cost, 5),
        "cost_per_correct": round(cost / final, 7) if final else None,
    }


def analyze(items, cache):
    rows = combo_rows(items, cache)
    table = {f"{pl}/{vl}": summarize(r) for (pl, vl), r in rows.items()}
    base = {r["id"]: r["final_ok"] for r in rows[("off", "medium")]}
    paired = {}
    for (pl, vl), r in rows.items():
        cur = {x["id"]: x["final_ok"] for x in r}
        ids = base.keys() & cur.keys()
        b = sum(cur[i] and not base[i] for i in ids)  # combo right, baseline wrong
        c = sum(base[i] and not cur[i] for i in ids)
        paired[f"{pl}/{vl}"] = {"better": b, "worse": c, "sign_test_p": sign_test_p(b, c)}
    return {"table": table, "paired_vs_off_medium": paired, "total_cache_spend_usd": round(cache_spend(cache), 5)}


def _factories():
    sys.path.insert(0, str(ROOT / "src"))
    from anthropic_llm import AnthropicSummarizer

    def make(level):
        return AnthropicSummarizer(model_id="claude-haiku-5-5", reasoning_effort=level)

    return make


def main(argv):
    sys.path.insert(0, str(ROOT / "src"))
    phase = argv[1] if len(argv) > 1 else "analyze"
    cap = float(os.environ.get("LIVE_SPEND_CAP_USD", "0") or 0)
    items = load_items()
    cache = load_cache()
    save = save_cache
    if phase == "analyze":
        print(json.dumps(analyze(items, cache), indent=1))
        return
    if not cap:
        sys.exit("set LIVE_SPEND_CAP_USD for a billed phase")
    make = _factories()
    try:
        {"plan": lambda: run_plan(items, make, cache, cap, save=save),
         "judge": lambda: run_judge(items, make, cache, cap, save=save),
         "retry": lambda: run_retry(items, make, make, cache, cap, save=save)}[phase]()
    except SpendCapReached as exc:
        print("STOPPED:", exc)
    save(cache)
    print(f"{phase} done; cache spend ${cache_spend(cache):.4f}")


if __name__ == "__main__":
    main(sys.argv)
