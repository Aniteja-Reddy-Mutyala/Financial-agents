"""Phase 1 live sanity check (not pytest, not part of eval/): confirms the
USE_STRUCTURED_PLAN=1 path produces correct END-TO-END answers for the
#69/#70 scenario shapes — plan -> verify -> dispatch -> REAL local-
simulation domain agent -> compose, with a real billed Anthropic Haiku
call at every LLM step (planner, verifier, each domain agent's own parse/
synthesize, composer) — not just correct content_source values in
isolation (that's measure_structured_planner.py). Uses tmp-file-backed
stores so nothing touches this project's real data/*.json.

Usage: python3 live_check_structured_plan.py [--reps N]
"""
import argparse
import os
import sys
import tempfile

sys.path.insert(0, "src")
os.environ["USE_STRUCTURED_PLAN"] = "1"

from anthropic_llm import AnthropicSummarizer
from calendar_agent import CalendarAgentGraph
from calendar_store import CalendarStore
from case_agent import CaseAgentGraph
from case_store import CaseStore
from email_agent import EmailAgentGraph
from email_store import EmailStore
from notification_agent import NotificationAgentGraph
from notification_store import NotificationStore
from orchestrator_agent import OrchestratorGraph
from research_agent import ResearchAgentGraph


def fresh_orchestrator(tmpdir, llm):
    # NotificationAgentGraph's own case_store=None means "the default Case
    # store if its file already exists, else no check" (edit-case-agent) —
    # that default is the real project's data/cases.json, NOT this tmpdir's
    # isolated one. Pass the SAME CaseStore instance the case agent uses so
    # notification's own best-effort case-id cross-check sees the same case,
    # instead of silently checking (or missing) a different file.
    case_store = CaseStore(os.path.join(tmpdir, "cases.json"))
    agents = {
        "case": CaseAgentGraph(llm=llm, case_store=case_store),
        "calendar": CalendarAgentGraph(llm=llm, calendar_store=CalendarStore(os.path.join(tmpdir, "calendar.json"))),
        "email": EmailAgentGraph(llm=llm, email_store=EmailStore(os.path.join(tmpdir, "email.json"))),
        "notification": NotificationAgentGraph(llm=llm, notification_store=NotificationStore(os.path.join(tmpdir, "notif.json")), case_store=case_store),
        "research": ResearchAgentGraph(llm=llm),
    }
    return OrchestratorGraph(llm=llm, agents=agents)


def check_issue69_shape(llm, rep):
    with tempfile.TemporaryDirectory() as tmp:
        orch = fresh_orchestrator(tmp, llm)
        turn_a_query = "open a BSA case for structuring activity on account 1234 and set it to high priority"
        turn_a = orch.handle(turn_a_query)
        print(f"\n--- #69-shape rep {rep}: turn A ({turn_a_query!r}) ---")
        print("answer:", turn_a.answer)
        print("subtasks:", turn_a.subtasks)

        history = [{"query": turn_a_query, "answer": turn_a.answer}]
        turn_b_query = (
            "book 20 minutes with the compliance officer tomorrow at 2pm, and email sam a heads up "
            "that the case priority got bumped to high"
        )
        turn_b = orch.handle(turn_b_query, history=history)
        print(f"--- #69-shape rep {rep}: turn B ({turn_b_query!r}) ---")
        print("answer:", turn_b.answer)
        print("subtasks:", turn_b.subtasks)
        for r in turn_b.subtask_results:
            print(f"  [{r['agent']}] content_source={r.get('content_source')} task_dispatched=<see trace>")
        print("trace:")
        print("\n".join(f"  {line}" for line in turn_b.trace if "dispatched to" in line or "content_source" in line))

        email_dispatched = next((line for line in turn_b.trace if line.startswith("[Planner] dispatched to email")), "")
        ok = "high" in email_dispatched.lower() and "priority" in email_dispatched.lower()
        print(f"RESULT #69-shape rep {rep}: {'PASS' if ok else 'FAIL'} (email task mentions the priority fact: {ok})")
        return ok


def check_issue70_shape(llm, rep):
    with tempfile.TemporaryDirectory() as tmp:
        orch = fresh_orchestrator(tmp, llm)
        turn_c_query = (
            "open a low priority BSA case for our review of cryptocurrency mixing exposure, "
            "and research recent FinCEN guidance on that topic for the case file"
        )
        turn_c = orch.handle(turn_c_query)
        print(f"\n--- #70-shape rep {rep}: turn C ({turn_c_query!r}) ---")
        print("answer:", turn_c.answer[:800])
        print("subtasks:", turn_c.subtasks)

        history = [{"query": turn_c_query, "answer": turn_c.answer}]
        turn_d_query = (
            "add a note to that case summarizing the research findings, and notify the compliance "
            "officer that the case was opened, medium severity"
        )
        turn_d = orch.handle(turn_d_query, history=history)
        print(f"--- #70-shape rep {rep}: turn D ({turn_d_query!r}) ---")
        print("answer:", turn_d.answer)
        print("subtasks:", turn_d.subtasks)

        # A Planner failure (e.g. a cascaded search outage) can make
        # OrchestratorGraph.handle() return a degraded answer with no
        # subtask_results at all - treat that as a FAIL, don't crash the
        # whole script on an AttributeError (found by a live re-run after
        # the ddgs->Tavily fallback was added).
        subtask_results = getattr(turn_d, "subtask_results", None) or []
        case_dispatched = next((line for line in turn_d.trace if line.startswith("[Planner] dispatched to case")), "")
        case_result = next((r for r in subtask_results if r["agent"] == "case"), None)
        entity_ref = (case_result or {}).get("entity_ref")
        # The earlier (pre-entity_ref) version of this check only asked
        # "did the dispatched text carry real content" and reported a false
        # PASS even though the real case agent failed to resolve the id
        # (issue #73's failure mode). Check the actual outcome instead: did
        # the case agent itself say it couldn't understand/resolve the case?
        case_answer = (case_result or {}).get("answer", "")
        case_understood = "couldn't understand" not in case_answer.lower() and "rephrase" not in case_answer.lower()
        content_attached = "[prior turn's result]" in case_dispatched
        ok = case_understood and content_attached
        print(f"RESULT #70-shape rep {rep}: {'PASS' if ok else 'FAIL'} "
              f"(case agent understood the request: {case_understood}; content attached: {content_attached}; entity_ref: {entity_ref})")
        print(f"  case agent's own answer: {case_answer[:300]}")
        print(f"  dispatched text: {case_dispatched[:400]}")
        return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=2)
    args = ap.parse_args()

    llm = AnthropicSummarizer()
    results69 = [check_issue69_shape(llm, i + 1) for i in range(args.reps)]
    results70 = [check_issue70_shape(llm, i + 1) for i in range(args.reps)]

    print("\n=== LIVE CHECK SUMMARY ===")
    print(f"#69-shape: {sum(results69)}/{len(results69)} passed")
    print(f"#70-shape: {sum(results70)}/{len(results70)} passed")


if __name__ == "__main__":
    main()
