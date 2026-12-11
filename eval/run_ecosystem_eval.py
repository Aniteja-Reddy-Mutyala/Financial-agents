"""Routing-quality eval for the top-level Planner (and optionally the
Verifier) across the full agent roster, against
eval/ecosystem_dataset.json (see generate_ecosystem_dataset.py). One real
LLM call per case (two with --with-verifier), provider per LLM_PROVIDER —
use groq (free). Never calls a domain agent, so no retrieval/Bedrock
embedding cost. Scores set-equality of routed agents vs `expected_agents`
(["none"] = non-request). Never aborts on a case: an LLM outage becomes a
flagged `planner_fallback` row, not a crash, mirroring the Planner's own
fail-safe contract. Writes eval/ecosystem_results.json.

Usage:
    python3 eval/run_ecosystem_eval.py --estimate-only
    LLM_PROVIDER=groq python3 eval/run_ecosystem_eval.py [--sample N] [--with-verifier] [--pace 3]
"""
import call_timeout; call_timeout.install()  # per-call wall-clock timeout (EVAL_CALL_TIMEOUT, default 90s)
import argparse
import json
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))

DATASET_PATH = HERE / "ecosystem_dataset.json"
RESULTS_PATH = HERE / "ecosystem_results.json"
DEFAULT_PACE_SECONDS = 3.0  # stays under Groq's per-minute token limit


def estimate(n, with_verifier):
    calls = n * (2 if with_verifier else 1)
    print(f"Estimated for {n} cases: ~{calls} LLM calls (planner{' + verifier' if with_verifier else ''}), "
          f"~{calls * (DEFAULT_PACE_SECONDS + 1) / 60:.0f} min at default pacing; no domain agents, no embeddings.")


def score_case(case, planner, verifier=None):
    """Runs one case; never raises. Returns a result dict."""
    row = {"case_id": case["case_id"], "category": case["category"], "query": case["query"],
           "expected_agents": case["expected_agents"]}
    try:
        plan = planner.handle(case["query"])
        actual = sorted({s["agent"] for s in plan.subtasks})
        row.update(actual_agents=actual, routing_correct=actual == case["expected_agents"],
                   planner_fallback=bool(getattr(plan, "used_fallback", False)), subtasks=plan.subtasks)
        if verifier is not None:
            v = verifier.handle(case["query"], plan.subtasks)
            # A correct plan should not be rejected; a rejected plan on a
            # correctly-routed case is a verifier false-positive.
            row.update(verifier_valid=bool(v.valid), verifier_feedback=v.feedback)
    except Exception as exc:  # noqa: BLE001 — eval must record, not abort
        row.update(error=f"{type(exc).__name__}: {exc}")
    return row


def summarize(results):
    scored = [r for r in results if "error" not in r]
    # An LLM outage looks like a routing miss (silent fallback to compliance);
    # report it separately so it isn't misread as a routing regression.
    infra = [r for r in scored if r["planner_fallback"] and r["expected_agents"] != ["compliance"]]
    print(f"\n=== Ecosystem routing: {len(scored)} scored, {len(results) - len(scored)} errored, "
          f"{len(infra)} planner-fallback misses (likely LLM outage/rate limit, not routing) ===")
    by_cat = defaultdict(list)
    for r in scored:
        by_cat[r["category"].split(":")[0]].append(r)
    print(f"{'category':24s} {'N':>4s} {'routing✓':>9s}")
    for cat, rows in sorted(by_cat.items()):
        print(f"{cat:24s} {len(rows):4d} {sum(r['routing_correct'] for r in rows) / len(rows):9.0%}")
    if scored:
        print(f"{'OVERALL':24s} {len(scored):4d} {sum(r['routing_correct'] for r in scored) / len(scored):9.0%}")
    vrows = [r for r in scored if "verifier_valid" in r]
    if vrows:
        ok = [r for r in vrows if r["routing_correct"]]
        fp = sum(not r["verifier_valid"] for r in ok)
        print(f"Verifier false rejections of correct plans: {fp}/{len(ok)}")
    misses = [r for r in scored if not r["routing_correct"]]
    print(f"\n{len(misses)} routing misses. First 10:")
    for r in misses[:10]:
        print(f"  [{r['category']}] {r['query']!r}: expected {r['expected_agents']} got {r['actual_agents']}")


def run(sample=None, with_verifier=False, pace=DEFAULT_PACE_SECONDS):
    from planner_agent import PlannerGraph
    from verifier_agent import VerifierGraph

    dataset = json.loads(DATASET_PATH.read_text())
    if sample:
        random.seed(20261124)
        dataset = random.sample(dataset, min(sample, len(dataset)))
    estimate(len(dataset), with_verifier)
    planner = PlannerGraph()
    verifier = VerifierGraph(llm=planner.llm) if with_verifier else None
    results = []
    for case in dataset:
        results.append(score_case(case, planner, verifier))
        time.sleep(pace)
    RESULTS_PATH.write_text(json.dumps(results, indent=2))
    print(f"Wrote {len(results)} results to {RESULTS_PATH}")
    summarize(results)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", type=int, default=None)
    ap.add_argument("--estimate-only", action="store_true")
    ap.add_argument("--with-verifier", action="store_true")
    ap.add_argument("--pace", type=float, default=DEFAULT_PACE_SECONDS)
    a = ap.parse_args()
    if a.estimate_only:
        n = len(json.loads(DATASET_PATH.read_text()))
        estimate(a.sample or n, a.with_verifier)
    else:
        run(sample=a.sample, with_verifier=a.with_verifier, pace=a.pace)
