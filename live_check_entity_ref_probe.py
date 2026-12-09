"""Probe for the residual "case opened indirectly" entity_ref gap (see the
shared notes / handoff for this exploration branch): live_check_structured_
plan.py's #70-shape check found entity_ref dropping to None in 2/5 reps, and
both failures had turn C's case-opening subtask depend on a same-turn
research result (content_source={"kind": "same_turn", ...}) rather than
being self-contained. This script runs turn C for REAL, classifies that
subtask's actual content_source kind from the Planner's own output (not a
guess), then runs turn D for real and records PASS/FAIL + entity_ref,
bucketed by the turn-C classification — to see if the correlation holds up
on more samples or was noise from a 5-rep sample.

Real, billed Anthropic Haiku calls (same cost profile as
live_check_structured_plan.py): each rep makes turn C's plan/case/research/
verify/compose calls, then turn D's.

Usage: python3 live_check_entity_ref_probe.py [--reps N]
"""
import argparse
import os
import sys
import tempfile

sys.path.insert(0, "src")
os.environ["USE_STRUCTURED_PLAN"] = "1"

from anthropic_llm import AnthropicSummarizer  # noqa: E402
from live_check_structured_plan import fresh_orchestrator  # noqa: E402

TURN_C_QUERY = (
    "open a low priority BSA case for our review of cryptocurrency mixing exposure, "
    "and research recent FinCEN guidance on that topic for the case file"
)
TURN_D_QUERY = (
    "add a note to that case summarizing the research findings, and notify the compliance "
    "officer that the case was opened, medium severity"
)


def classify_turn_c(turn_c) -> str:
    """direct | same_turn_dependent | no_case_subtask | unknown_kind"""
    case_subtask = next((s for s in (turn_c.subtasks or []) if s.get("agent") == "case"), None)
    if case_subtask is None:
        return "no_case_subtask"
    kind = (case_subtask.get("content_source") or {}).get("kind", "self")
    if kind == "same_turn":
        return "same_turn_dependent"
    if kind == "self":
        return "direct"
    return f"unknown_kind:{kind}"


def run_one(llm, rep: int) -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        orch = fresh_orchestrator(tmp, llm)
        turn_c = orch.handle(TURN_C_QUERY)
        turn_c_class = classify_turn_c(turn_c)
        print(f"\n--- rep {rep}: turn C classification = {turn_c_class} ---")
        print("turn C subtasks:", turn_c.subtasks)

        history = [{"query": TURN_C_QUERY, "answer": turn_c.answer}]
        turn_d = orch.handle(TURN_D_QUERY, history=history)

        subtask_results = getattr(turn_d, "subtask_results", None) or []
        case_result = next((r for r in subtask_results if r["agent"] == "case"), None)
        entity_ref = (case_result or {}).get("entity_ref")
        case_answer = (case_result or {}).get("answer", "")
        case_dispatched = next(
            (line for line in turn_d.trace if line.startswith("[Planner] dispatched to case")), ""
        )
        case_understood = "couldn't understand" not in case_answer.lower() and "rephrase" not in case_answer.lower()
        content_attached = "[prior turn's result]" in case_dispatched
        passed = case_understood and content_attached

        print(f"turn D case entity_ref: {entity_ref}")
        print(f"turn D case answer: {case_answer[:200]}")
        print(f"RESULT rep {rep}: {'PASS' if passed else 'FAIL'} "
              f"(turn_c_class={turn_c_class}, entity_ref={entity_ref}, understood={case_understood}, content_attached={content_attached})")

        return {
            "rep": rep,
            "turn_c_class": turn_c_class,
            "passed": passed,
            "entity_ref": entity_ref,
            "entity_ref_present": entity_ref is not None,
        }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=12)
    args = ap.parse_args()

    llm = AnthropicSummarizer()
    rows = [run_one(llm, i + 1) for i in range(args.reps)]

    buckets: dict = {}
    for row in rows:
        b = buckets.setdefault(row["turn_c_class"], {"n": 0, "passed": 0, "entity_ref_present": 0})
        b["n"] += 1
        b["passed"] += int(row["passed"])
        b["entity_ref_present"] += int(row["entity_ref_present"])

    print("\n=== PROBE SUMMARY ===")
    for cls, b in sorted(buckets.items()):
        print(f"{cls}: {b['passed']}/{b['n']} passed, entity_ref present {b['entity_ref_present']}/{b['n']}")


if __name__ == "__main__":
    main()
