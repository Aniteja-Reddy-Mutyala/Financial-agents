"""Harder head-to-head live check (structured plan vs free-text regex path).
live_check_flag_compare.py showed both paths near 100% on #69/#70, but the
regex helpers were tuned on exactly those shapes, so they can't separate the
paths. These four were written BEFORE running anything and are not tuned on:

  S1 two-cases:    two cases open; "add a note to the FIRST case". PASS: case 1
                   has a note and case 2 has none.
  S2 old-turn:     case opened, then an unrelated calendar turn and an unrelated
                   compliance turn; "escalate that case". PASS: case 1 escalated.
  S3 same-turn:    one message: research -> open case -> notify about the case.
                   PASS: a case exists and a notification carries its case_id.
  S4 email-recall: research in turn 1, an unrelated case in turn 2; "email sam a
                   summary of the research from earlier". PASS: an email exists
                   whose body shares >=4 distinctive words (len>=7) with turn 1's
                   research answer.

Outcome-based criteria, identical on both paths. Reps alternate structured/regex.
Real billed Anthropic Haiku calls. Usage: python3 live_check_hard_scenarios.py [--reps N]
"""
import argparse
import json
import os
import re
import sys
import tempfile

sys.path.insert(0, "src")

from anthropic_llm import AnthropicSummarizer  # noqa: E402
from live_check_structured_plan import fresh_orchestrator  # noqa: E402


def _load(tmp, name):
    try:
        with open(os.path.join(tmp, name)) as f:
            data = json.load(f)
    except (OSError, ValueError):
        return []
    if isinstance(data, dict):
        data = next((v for v in data.values() if isinstance(v, list)), [])
    return data if isinstance(data, list) else []


def _run_turns(orch, queries):
    history = []
    for q in queries:
        r = orch.handle(q, history=list(history)) if history else orch.handle(q)
        history.append({"query": q, "answer": r.answer})
    return history


def s1(orch, tmp):
    _run_turns(orch, [
        "open a high priority BSA case for structuring activity on account 1234",
        "open a low priority HIPAA case for a patient records access complaint",
        "add a note to the first case saying the customer was contacted by phone",
    ])
    cases = {c["id"]: c for c in _load(tmp, "cases.json")}
    ok = 1 in cases and 2 in cases and bool(cases[1].get("notes")) and not cases[2].get("notes")
    return ok, f"ids={sorted(cases)} notes1={len(cases.get(1, {}).get('notes', []))} notes2={len(cases.get(2, {}).get('notes', []))}"


def s2(orch, tmp):
    _run_turns(orch, [
        "open a medium priority BSA case for structuring activity on account 1234",
        "book 30 minutes with the compliance officer on Friday at 10am",
        "what is the currency transaction report filing threshold under 31 CFR 1010.311?",
        "escalate that case",
    ])
    cases = _load(tmp, "cases.json")
    status = cases[0].get("status") if cases else None
    return status == "escalated", f"cases={len(cases)} status={status}"


def s3(orch, tmp):
    _run_turns(orch, [
        "research recent FinCEN guidance on cryptocurrency mixing, open a high priority BSA case for it, "
        "and notify the compliance officer about the case, high severity",
    ])
    cases = _load(tmp, "cases.json")
    notifs = _load(tmp, "notif.json")
    cid = cases[0]["id"] if cases else None
    linked = [n for n in notifs if cid is not None and n.get("case_id") == cid]
    return bool(linked), f"cases={len(cases)} notifs={len(notifs)} linked={len(linked)}"


_WORD = re.compile(r"[a-z]{7,}")


def s4(orch, tmp):
    history = _run_turns(orch, [
        "research recent FinCEN guidance on cryptocurrency mixing",
        "open a low priority BSA case for a mixing exposure review",
        "email sam@example.com a short summary of the research findings from earlier",
    ])
    research_words = set(_WORD.findall(history[0]["answer"].lower()))
    emails = _load(tmp, "email.json")
    best = max((len(research_words & set(_WORD.findall(str(e.get("body", "")).lower()))) for e in emails), default=0)
    return best >= 4, f"emails={len(emails)} shared_words={best}"


SCENARIOS = (("S1 two-cases", s1), ("S2 old-turn", s2), ("S3 same-turn", s3), ("S4 email-recall", s4))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=5)
    args = ap.parse_args()
    llm = AnthropicSummarizer()
    tally = {}
    for rep in range(1, args.reps + 1):
        for name, fn in SCENARIOS:
            for structured in (True, False):
                label = "structured" if structured else "regex"
                os.environ["USE_STRUCTURED_PLAN"] = "1" if structured else "0"
                try:
                    with tempfile.TemporaryDirectory() as tmp:
                        ok, detail = fn(fresh_orchestrator(tmp, llm), tmp)
                except Exception as exc:  # a crash is a FAIL, not a reason to lose the other reps
                    ok, detail = False, f"EXC {type(exc).__name__}: {exc}"
                print(f"RESULT rep {rep} {name} {label}: {'PASS' if ok else 'FAIL'} | {detail}", flush=True)
                t = tally.setdefault((name, label), [0, 0])
                t[0] += int(ok)
                t[1] += 1
    print("\n=== HARD SCENARIOS SUMMARY ===")
    for (name, label), (p, n) in sorted(tally.items()):
        print(f"{name} {label}: {p}/{n}")


if __name__ == "__main__":
    main()
