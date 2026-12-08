"""One-off measurement script (not part of eval/ or pytest) for the
schema-based Planner prototype explored in src/subtask_schema.py and
src/structured_planner_prompts.py. Screens how reliably a real LLM fills
content_source (self/same_turn/history_turn/entity) correctly, following
CLAUDE.md's run-budget rules: dev set at 3 reps, held-out at 5 reps only if
the dev screen clears the bar, at most 2 "candidates" (here: one prompt, one
provider — see report).

Usage:
    python3 measure_structured_planner.py --set dev --provider groq
    python3 measure_structured_planner.py --set heldout --provider groq

Each item in DEV_SET/HELDOUT_SET carries its own ground truth (the kind of
content_source the correct answer actually is, decided by me, not the LLM)
so grading is independent of the model being measured.
"""
import argparse
import json
import os
import sys
import time
from collections import Counter

sys.path.insert(0, "src")

from structured_planner_prompts import STRUCTURED_PLANNER_SYSTEM_PROMPT, build_structured_planner_message
from subtask_schema import parse_structured_plan

AVAILABLE_AGENTS = {"compliance", "research", "calendar", "email", "case", "notification", "document"}


def h(query, answer):
    return {"query": query, "answer": answer}


# Each item: id, query, history, expect {agent, kind, value(optional), lenient_kinds(optional)}
# lenient_kinds: additional kinds that are a reasonable/functional near-miss,
# not a clean hit, reported separately (strict vs lenient accuracy).
DEV_SET = [
    dict(
        id="dev1_email_history_not_same_turn",
        query="11am works, lock in the 2pm slot with Jane instead, and let sam know the budget got approved",
        history=[h("approve the Q3 compliance budget", "Q3 compliance budget approved.")],
        expect=dict(agent="email", kind="history_turn"),
    ),
    dict(
        id="dev2_email_same_turn_correct",
        query="research the GDPR breach notification rules and then send a summary of that to legal@",
        history=None,
        expect=dict(agent="email", kind="same_turn"),
    ),
    dict(
        id="dev3_notification_same_turn_new_case",
        query="open a new case for the wire-fraud pattern on account 4471, and notify the compliance officer that a new case was opened",
        history=None,
        expect=dict(agent="notification", kind="same_turn"),
    ),
    dict(
        id="dev4_case_entity_from_history",
        query="add a note to that case saying the client responded to our inquiry",
        history=[h("open a case for suspicious wire transfers on account 9981", "Case 14 opened for suspicious wire transfer activity.")],
        expect=dict(agent="case", kind="entity", value=14, lenient_kinds=["history_turn"]),
    ),
    dict(
        id="dev5_case_explicit_id_self",
        query="escalate case 14 to high priority",
        history=None,
        expect=dict(agent="case", kind="self", value=14, lenient_kinds=["entity"]),
    ),
    dict(
        id="dev6_document_followup_history",
        query="whats its status",
        history=[h("submit the Q3 HIPAA access log for review", "Document #4 submitted for review.")],
        expect=dict(agent="document", kind="history_turn"),
    ),
    dict(
        id="dev7_calendar_followup_history",
        query="move it to friday, same time",
        history=[h("book a meeting with Jane next Tuesday at 2pm", "Booked: meeting with Jane, Dec 9, 2pm.")],
        expect=dict(agent="calendar", kind="history_turn"),
    ),
    dict(
        id="dev8_compliance_self_no_history",
        query="what's the CTR filing threshold for currency transactions?",
        history=None,
        expect=dict(agent="compliance", kind="self"),
    ),
    dict(
        id="dev9_calendar_self_no_history",
        query="book a 30 minute call with the auditor next Monday at 10am",
        history=None,
        expect=dict(agent="calendar", kind="self"),
    ),
    dict(
        id="dev10_notification_history_from_case_close",
        query="tell the compliance officer that it's been handled",
        history=[h("close case 9", "Case 9 closed.")],
        expect=dict(agent="notification", kind="history_turn"),
    ),
]

HELDOUT_SET = [
    dict(
        id="ho1_email_history_not_same_turn",
        query="go ahead with that time, and tell priya the incident severity got upgraded to critical",
        history=[h("mark the incident as critical", "Incident severity set to critical.")],
        expect=dict(agent="email", kind="history_turn"),
    ),
    dict(
        id="ho2_email_same_turn_correct",
        query="look up recent OCC guidance on third-party risk and forward the findings to the audit team",
        history=None,
        expect=dict(agent="email", kind="same_turn"),
    ),
    dict(
        id="ho3_notification_same_turn_new_case",
        query="open a case for round-dollar structuring on account 5523, and alert the officer that a new case needs review",
        history=None,
        expect=dict(agent="notification", kind="same_turn"),
    ),
    dict(
        id="ho4_case_entity_from_history",
        query="update that case with today's client call outcome",
        history=[h("file a case for unusual ACH activity on account 3310", "Case 22 filed for unusual ACH activity.")],
        expect=dict(agent="case", kind="entity", value=22, lenient_kinds=["history_turn"]),
    ),
    dict(
        id="ho5_document_explicit_id_self",
        query="reject document review 9, missing signature",
        history=None,
        expect=dict(agent="document", kind="self"),
    ),
    dict(
        id="ho6_email_followup_history",
        query="did they accept?",
        history=[h("email jane asking if she can make the 3pm slot", "Email sent to Jane.")],
        expect=dict(agent="email", kind="history_turn"),
    ),
    dict(
        id="ho7_case_followup_no_number",
        query="bump it to high too",
        history=[h("open a case for suspicious international wires", "Case 31 opened.")],
        expect=dict(agent="case", kind="entity", value=31, lenient_kinds=["history_turn"]),
    ),
    dict(
        id="ho8_compliance_self_no_history",
        query="what does HIPAA require for breach notification timing?",
        history=None,
        expect=dict(agent="compliance", kind="self"),
    ),
    dict(
        id="ho9_email_self_no_history",
        query="search my inbox for anything from compliance this week",
        history=None,
        expect=dict(agent="email", kind="self"),
    ),
    dict(
        id="ho10_new_question_despite_history_issue44_probe",
        query="unrelated question now: what's the SOX retention period for audit workpapers?",
        history=[
            h("what does 21 CFR part 11 require for e-signatures?", "Part 11 requires unique, non-reusable e-signatures tied to records..."),
            h("how long must Part 11 audit trails be retained?", "Audit trail retention follows the underlying record's retention period..."),
        ],
        expect=dict(agent="compliance", kind="self"),
    ),
]


def make_llm(provider: str):
    if provider == "groq":
        from groq_llm import GroqSummarizer
        return GroqSummarizer()
    if provider == "anthropic":
        from anthropic_llm import AnthropicSummarizer
        return AnthropicSummarizer()
    raise ValueError(f"unknown provider {provider!r}")


def grade(subtasks, expect):
    """Returns (strict_hit: bool, lenient_hit: bool, detail: str)."""
    match = next((s for s in subtasks if s["agent"] == expect["agent"]), None)
    if match is None:
        return False, False, "agent_missing"
    cs = match.get("content_source") or {"kind": "self"}
    kind = cs.get("kind", "self")
    want = expect["kind"]
    if kind == want:
        if want == "entity" and "value" in expect:
            ok = cs.get("entity_id") == expect["value"]
            return ok, ok, "entity_id_mismatch" if not ok else "exact"
        return True, True, "exact"
    lenient_kinds = expect.get("lenient_kinds", [])
    if kind in lenient_kinds:
        return False, True, f"lenient:{kind}_not_{want}"
    return False, False, f"wrong:{kind}_not_{want}"


def run_set(name, items, reps, provider):
    llm = make_llm(provider)
    results = []
    confusion = Counter()
    for item in items:
        for rep in range(reps):
            msg = build_structured_planner_message(item["query"], history=item["history"])
            t0 = time.time()
            try:
                raw = llm.chat(STRUCTURED_PLANNER_SYSTEM_PROMPT, msg)
                subtasks, err = parse_structured_plan(raw, AVAILABLE_AGENTS)
                if err:
                    strict, lenient, detail = False, False, f"parse_error:{err}"
                else:
                    strict, lenient, detail = grade(subtasks, item["expect"])
            except Exception as exc:  # LLM call failure (rate limit, etc.)
                raw, subtasks, err = None, [], str(exc)
                strict, lenient, detail = False, False, f"llm_error:{type(exc).__name__}"
            dt = time.time() - t0
            confusion[detail] += 1
            results.append(dict(
                id=item["id"], rep=rep, expect=item["expect"], raw=raw, subtasks=subtasks,
                strict=strict, lenient=lenient, detail=detail, seconds=round(dt, 2),
            ))
            print(f"[{name}] {item['id']} rep{rep+1}: strict={strict} lenient={lenient} detail={detail}")
    return results, confusion


def summarize(results, items, reps):
    per_item = {}
    for item in items:
        rows = [r for r in results if r["id"] == item["id"]]
        strict_hits = sum(r["strict"] for r in rows)
        lenient_hits = sum(r["lenient"] for r in rows)
        per_item[item["id"]] = dict(
            strict=f"{strict_hits}/{len(rows)}",
            lenient=f"{lenient_hits}/{len(rows)}",
            majority_strict=strict_hits >= (len(rows) / 2),
        )
    n = len(results)
    overall_strict = sum(r["strict"] for r in results) / n if n else 0.0
    overall_lenient = sum(r["lenient"] for r in results) / n if n else 0.0
    majority_strict_rate = sum(v["majority_strict"] for v in per_item.values()) / len(items) if items else 0.0
    return dict(per_item=per_item, overall_strict=overall_strict, overall_lenient=overall_lenient,
                majority_strict_rate=majority_strict_rate, n_calls=n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", choices=["dev", "heldout"], required=True)
    ap.add_argument("--provider", choices=["groq", "anthropic"], default="groq")
    ap.add_argument("--reps", type=int, default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    items = DEV_SET if args.set == "dev" else HELDOUT_SET
    default_reps = 3 if args.set == "dev" else 5
    reps = args.reps or default_reps

    results, confusion = run_set(args.set, items, reps, args.provider)
    summary = summarize(results, items, reps)

    print("\n=== SUMMARY ===")
    print(f"set={args.set} provider={args.provider} reps={reps} n_calls={summary['n_calls']}")
    print(f"overall strict accuracy: {summary['overall_strict']:.1%}")
    print(f"overall lenient accuracy: {summary['overall_lenient']:.1%}")
    print(f"per-query majority-strict rate: {summary['majority_strict_rate']:.1%}")
    print("\nper-item:")
    for k, v in summary["per_item"].items():
        print(f"  {k}: strict={v['strict']} lenient={v['lenient']} majority_strict={v['majority_strict']}")
    print("\nconfusion/detail counts:")
    for k, v in confusion.most_common():
        print(f"  {k}: {v}")

    out_path = args.out or f"eval_structured_planner_{args.set}_{args.provider}.json"
    with open(out_path, "w") as f:
        json.dump(dict(set=args.set, provider=args.provider, reps=reps, summary=summary,
                        confusion=dict(confusion), results=results), f, indent=2, default=str)
    print(f"\nwrote {out_path}")


if __name__ == "__main__":
    main()
