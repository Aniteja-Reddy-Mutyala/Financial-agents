"""Head-to-head live check: the same #69/#70 scenarios with USE_STRUCTURED_PLAN
on vs off (the free-text regex path). Uses OUTCOME-based pass criteria that mean
the same on both paths (the older live_check_structured_plan.py #70 check looks
for the structured path's "[prior turn's result]" marker, which the regex path
never emits, so it can't be used to compare).

  #69 PASS: the email agent was dispatched and its task mentions high + priority.
  #70 PASS: after turn D the case store holds a case with at least one note
            (the note actually got written to the case turn C opened).

Reps alternate structured/regex so provider drift hits both equally.
Real billed Anthropic Haiku calls. Usage: python3 live_check_flag_compare.py [--reps N]
"""
import argparse
import json
import os
import sys
import tempfile

sys.path.insert(0, "src")

from anthropic_llm import AnthropicSummarizer  # noqa: E402
from live_check_structured_plan import fresh_orchestrator  # noqa: E402

TURN_A = "open a BSA case for structuring activity on account 1234 and set it to high priority"
TURN_B = (
    "book 20 minutes with the compliance officer tomorrow at 2pm, and email sam a heads up "
    "that the case priority got bumped to high"
)
TURN_C = (
    "open a low priority BSA case for our review of cryptocurrency mixing exposure, "
    "and research recent FinCEN guidance on that topic for the case file"
)
TURN_D = (
    "add a note to that case summarizing the research findings, and notify the compliance "
    "officer that the case was opened, medium severity"
)


def _set_flag(structured: bool):
    os.environ["USE_STRUCTURED_PLAN"] = "1" if structured else "0"


def run_69(llm, structured: bool) -> dict:
    _set_flag(structured)
    with tempfile.TemporaryDirectory() as tmp:
        orch = fresh_orchestrator(tmp, llm)
        a = orch.handle(TURN_A)
        b = orch.handle(TURN_B, history=[{"query": TURN_A, "answer": a.answer}])
        email_line = next((l for l in b.trace if l.startswith("[Planner] dispatched to email")), "")
        ok = "high" in email_line.lower() and "priority" in email_line.lower()
        return {"ok": ok, "detail": email_line[:300]}


def run_70(llm, structured: bool) -> dict:
    _set_flag(structured)
    with tempfile.TemporaryDirectory() as tmp:
        orch = fresh_orchestrator(tmp, llm)
        c = orch.handle(TURN_C)
        orch.handle(TURN_D, history=[{"query": TURN_C, "answer": c.answer}])
        try:
            with open(os.path.join(tmp, "cases.json")) as f:
                cases = json.load(f)
        except (OSError, ValueError):
            cases = []
        noted = [x for x in cases if x.get("notes")]
        return {"ok": bool(noted), "detail": f"cases={len(cases)} cases_with_notes={len(noted)}"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=5)
    args = ap.parse_args()
    llm = AnthropicSummarizer()
    tally = {}
    for rep in range(1, args.reps + 1):
        for shape, fn in (("#69", run_69), ("#70", run_70)):
            for structured in (True, False):
                label = "structured" if structured else "regex"
                try:
                    r = fn(llm, structured)
                except Exception as exc:  # a crash is a FAIL, not a reason to lose the other reps
                    r = {"ok": False, "detail": f"EXC {type(exc).__name__}: {exc}"}
                print(f"RESULT rep {rep} {shape} {label}: {'PASS' if r['ok'] else 'FAIL'} | {r['detail']}", flush=True)
                t = tally.setdefault((shape, label), [0, 0])
                t[0] += int(r["ok"])
                t[1] += 1
    print("\n=== FLAG COMPARE SUMMARY ===")
    for (shape, label), (p, n) in sorted(tally.items()):
        print(f"{shape} {label}: {p}/{n}")


if __name__ == "__main__":
    main()
