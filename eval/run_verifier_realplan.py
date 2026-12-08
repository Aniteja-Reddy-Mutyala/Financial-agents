"""Scoring extras for the real-plan Verifier eval (eval/verifier_realplan_set.json).
The run loop and base metrics are eval/run_verifier_eval.py's (run_split /
summarize); this adds what caveat A needs: per-category accuracy and whether
the weaker models' "same request assigned to every agent" rejection shows up
on REAL multi-agent plans. Pure logic, no network.
"""
import re
from pathlib import Path

import run_verifier_eval as rv

SET_PATH = Path(rv.EVAL) / "verifier_realplan_set.json"
CATEGORIES = ("real_good_single", "real_good_multi", "real_good_none", "real_bad")
# The artifact seen on the synthetic set: feedback saying one request was handed to every agent.
_SAME_REQUEST = re.compile(
    r"same\s+(?:request|task|query|text)|identical|every\s+agent|all\s+(?:the\s+)?agents|each\s+agent|"
    r"duplicat|redundan|instead\s+of\s+splitting|not\s+(?:been\s+)?split", re.I)


def load_verified():
    return rv.load_verified(SET_PATH)


def per_category(results):
    out = {}
    for cat in CATEGORIES:
        runs = [x for r in results if not r["infra_fail"] and r["category"] == cat for x in r["runs"]]
        out[cat] = rv.rate(sum(x["correct"] for x in runs), len(runs))
    return out


def same_request_artifact(results):
    """Among REJECTED good multi-agent runs, how many carry 'same request to every agent' feedback."""
    rej = [x for r in results if not r["infra_fail"] and r["category"] == "real_good_multi" for x in r["runs"] if not x["valid"]]
    hit = [x for x in rej if _SAME_REQUEST.search(x.get("feedback") or "")]
    multi_runs = sum(len(r["runs"]) for r in results if not r["infra_fail"] and r["category"] == "real_good_multi")
    return {
        "good_multi_runs": multi_runs, "good_multi_rejected": rv.rate(len(rej), multi_runs),
        "rejected_with_same_request_feedback": rv.rate(len(hit), len(rej)),
        "examples": [x["feedback"][:160] for x in hit[:3]],
    }


def summarize_realplan(results, rec=None, totals=None, cost=None, stopped=None, meta=None):
    out = rv.summarize(results, rec, totals, cost, stopped, meta)
    out["accuracy_by_category"] = per_category(results)
    out["same_request_artifact"] = same_request_artifact(results)
    return out


def stop_rule(summary):
    """Early-stop screen applied to the dev split before held-out (same limits as the first study)."""
    fr, fa = summary["false_reject"], summary["false_approve_llm_reachable"]
    if summary["format_violations"] > 0.10 * max(summary["llm_calls_reached"], 1):
        return "format violations over 10%"
    if fr["n"] and fr["rate"] > 0.30:
        return "false-reject over 30%"
    if fa["n"] and fa["rate"] > 0.50:
        return "false-approve over 50% on LLM-reachable bad plans"
    return None
