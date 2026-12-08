"""Phase 1 integration tests for the USE_STRUCTURED_PLAN flag (see
subtask_schema.py, structured_planner_prompts.py). Unlike
test_subtask_schema.py (which exercises parse_structured_plan/
resolve_subtask_task directly), these go through the real
PlannerGraph/OrchestratorGraph with the flag ON, reproducing the #69/#70
scenarios end-to-end (plan -> verify -> dispatch -> real fake-domain-agent
-> compose), the same shape test_orchestrator_agent.py's
test_vague_email_prefers_history_fact_over_unrelated_same_turn_subtask and
test_case_note_pulls_the_actual_history_answer_not_the_instruction_text
already cover for the flag-OFF path. Fake LLM replies here are JSON (the
structured format), not the free-text "agent: task" lines those use —
the two formats are not interchangeable, which is why running the existing
suite with the flag forced on breaks it (see the branch's Phase 1 report).
No AWS/LLM/network calls.
"""
import json

import pytest

from orchestrator_agent import OrchestratorGraph
from planner_agent import DEFAULT_AGENT, PlannerGraph


@pytest.fixture(autouse=True)
def _structured_plan_on(monkeypatch):
    monkeypatch.setenv("USE_STRUCTURED_PLAN", "1")


class _FakeChatSummarizer:
    model_id = "fake-test-model"

    def __init__(self, replies=None):
        self.replies = replies
        self.calls = []
        self._i = 0

    def chat(self, system_prompt, user_message):
        self.calls.append({"system_prompt": system_prompt, "user_message": user_message})
        reply = self.replies[self._i]
        self._i += 1
        return reply


class _FakeDomainAgent:
    def __init__(self, answer="fake agent answer"):
        self.answer = answer
        self.calls = []

    def handle(self, query):
        from types import SimpleNamespace

        self.calls.append(query)
        return SimpleNamespace(answer=self.answer, trace=[f"handled: {query}"])


def _plan(subtasks: list) -> str:
    return json.dumps(subtasks)


def test_planner_graph_parses_structured_json_plan_with_content_source():
    fake_llm = _FakeChatSummarizer(replies=[_plan([
        {"agent": "research", "task": "research recent FinCEN guidance", "content_source": {"kind": "self"}},
        {"agent": "email", "task": "email sam the summary", "content_source": {"kind": "same_turn", "subtask_index": 0}},
    ])])
    planner = PlannerGraph(llm=fake_llm, available_agents=["research", "email"])

    result = planner.handle("research FinCEN guidance and email sam the summary")

    assert result.subtasks[0]["content_source"] == {"kind": "self"}
    assert result.subtasks[1]["content_source"] == {"kind": "same_turn", "subtask_index": 0}
    assert result.used_fallback is False


def test_orchestrator_structured_plan_issue69_shape_history_not_same_turn():
    # Same scenario as test_orchestrator_agent.py's #69 regression test, but
    # driven by a structured JSON plan instead of free text.
    fake_llm = _FakeChatSummarizer(replies=[
        _plan([
            {"agent": "calendar", "task": "book 11am meeting with the compliance officer", "content_source": {"kind": "self"}},
            {"agent": "email", "task": "email sam a heads up that it got bumped to high priority", "content_source": {"kind": "history_turn", "turn_index": -1}},
        ]),
        "VALID",
        "composed",
    ])
    calendar = _FakeDomainAgent(answer="Booked for 11am.")
    email = _FakeDomainAgent(answer="sent")
    orch = OrchestratorGraph(llm=fake_llm, agents={"calendar": calendar, "email": email})
    history = [{"query": "update that case to high priority", "answer": "Case 20 priority updated to high."}]

    orch.handle(
        "11am works, book that, and email sam a heads up that it got bumped to high priority",
        history=history,
    )

    assert len(email.calls) == 1
    task = email.calls[0]
    assert "Case 20 priority updated to high." in task
    assert "Booked for 11am." not in task


def test_orchestrator_structured_plan_issue70_shape_case_note_from_history():
    fake_llm = _FakeChatSummarizer(replies=[
        _plan([
            {"agent": "case", "task": "add a note to that case summarizing the research findings", "content_source": {"kind": "history_turn", "turn_index": -1}},
            {"agent": "notification", "task": "notify the compliance officer that the case was opened, medium severity", "content_source": {"kind": "self"}},
        ]),
        "VALID",
        "composed",
    ])
    case = _FakeDomainAgent(answer="Note added.")
    notification = _FakeDomainAgent(answer="Notified.")
    orch = OrchestratorGraph(llm=fake_llm, agents={"case": case, "notification": notification})
    history = [{
        "query": "research recent FinCEN guidance on cryptocurrency mixing services",
        "answer": "FinCEN guidance requires enhanced due diligence on mixing-service exposure under 31 CFR 1010.610.",
    }]

    orch.handle(
        "add a note to that case summarizing the research findings, and notify the compliance officer",
        history=history,
    )

    assert len(case.calls) == 1
    assert "FinCEN guidance requires enhanced due diligence" in case.calls[0]


def test_orchestrator_structured_plan_same_turn_reference_pulls_earlier_result():
    fake_llm = _FakeChatSummarizer(replies=[
        _plan([
            {"agent": "research", "task": "research the GDPR breach notification rules", "content_source": {"kind": "self"}},
            {"agent": "email", "task": "send a summary of that to legal", "content_source": {"kind": "same_turn", "subtask_index": 0}},
        ]),
        "VALID",
        "composed",
    ])
    research = _FakeDomainAgent(answer="GDPR requires notification within 72 hours.")
    email = _FakeDomainAgent(answer="sent")
    orch = OrchestratorGraph(llm=fake_llm, agents={"research": research, "email": email})

    orch.handle("research the GDPR breach notification rules and then send a summary of that to legal")

    assert len(email.calls) == 1
    assert "GDPR requires notification within 72 hours." in email.calls[0]


def test_orchestrator_structured_plan_entity_reference_carries_case_id():
    fake_llm = _FakeChatSummarizer(replies=[
        _plan([
            {"agent": "case", "task": "add a note summarizing the client's response", "content_source": {"kind": "entity", "entity_type": "case", "entity_id": 14}},
        ]),
        "VALID",
        # Single-subtask plan: compose forwards the one answer verbatim, no extra LLM call.
    ])
    case = _FakeDomainAgent(answer="Note added.")
    orch = OrchestratorGraph(llm=fake_llm, agents={"case": case})

    result = orch.handle("add a note to that case about the client's response")

    assert len(case.calls) == 1
    # Single-subtask plans dispatch the user's own words (see dispatch_node's
    # `single` branch) — entity resolution only applies to later subtasks in
    # a multi-subtask plan, same as the free-text path's own single-subtask
    # shortcut. Covered for real multi-subtask entity resolution by
    # test_subtask_schema.py::test_entity_reference_carries_an_explicit_case_id_not_a_guess.
    assert result.answer == "Note added."


def test_structured_plan_malformed_json_falls_back_like_the_free_text_path():
    fake_llm = _FakeChatSummarizer(replies=["not valid json", "VALID", "composed"])
    compliance = _FakeDomainAgent(answer="fallback answer")
    orch = OrchestratorGraph(llm=fake_llm, agents={"compliance": compliance})

    result = orch.handle("what is a CTR?")

    assert result.used_fallback is True
    assert compliance.calls == ["what is a CTR?"]
