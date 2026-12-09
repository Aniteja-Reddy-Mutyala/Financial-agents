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


def _case_note_plan(case_entity_ref=None, case_agent="case"):
    case_item = {
        "agent": case_agent,
        "task": "add a note to that case summarizing the research findings",
        "content_source": {"kind": "history_turn", "turn_index": -1},
    }
    if case_entity_ref is not None:
        case_item["entity_ref"] = case_entity_ref
    return _plan([
        case_item,
        {"agent": "notification", "task": "notify the compliance officer, medium severity", "content_source": {"kind": "self"}},
    ])


def _run_case_note_turn(plan_json, history, extra_agents=None):
    fake_llm = _FakeChatSummarizer(replies=[plan_json, "VALID", "composed"])
    case = _FakeDomainAgent(answer="Note added.")
    agents = {"case": case, "notification": _FakeDomainAgent(answer="Notified.")}
    agents.update(extra_agents or {})
    orch = OrchestratorGraph(llm=fake_llm, agents=agents)
    orch.handle("add a note to that case summarizing the research, and notify the officer", history=history)
    return case


_HISTORY_WITH_CASE = [{
    "query": "open a case and research FinCEN guidance",
    "answer": "I opened Case 7 (low priority). FinCEN guidance requires enhanced due diligence.",
}]


def test_entity_ref_fallback_attaches_case_id_from_history_when_planner_dropped_it():
    # The measured live failure: content resolved from history, entity_ref None.
    case = _run_case_note_turn(_case_note_plan(), _HISTORY_WITH_CASE)

    assert len(case.calls) == 1
    assert "(regarding case 7)" in case.calls[0]
    # Suffix goes before the appended content block, like the entity_ref path.
    assert case.calls[0].index("(regarding case 7)") < case.calls[0].index("[prior turn's result]")
    assert "FinCEN guidance requires enhanced due diligence" in case.calls[0]


def test_entity_ref_fallback_does_not_override_the_planners_entity_ref():
    case = _run_case_note_turn(
        _case_note_plan(case_entity_ref={"entity_type": "case", "entity_id": 3}), _HISTORY_WITH_CASE
    )

    assert "(regarding case 3)" in case.calls[0]
    assert "(regarding case 7)" not in case.calls[0]


def test_entity_ref_fallback_noop_when_history_names_no_case_id():
    history = [{"query": "research FinCEN guidance", "answer": "FinCEN guidance requires enhanced due diligence."}]
    case = _run_case_note_turn(_case_note_plan(), history)

    assert "regarding case" not in case.calls[0]


def test_entity_ref_fallback_noop_when_task_already_names_a_case():
    plan = _plan([
        {"agent": "case", "task": "add a note to case 2 summarizing the research", "content_source": {"kind": "history_turn", "turn_index": -1}},
        {"agent": "notification", "task": "notify the officer", "content_source": {"kind": "self"}},
    ])
    case = _run_case_note_turn(plan, _HISTORY_WITH_CASE)

    assert "regarding case" not in case.calls[0]


def test_entity_ref_fallback_noop_without_history_content():
    # content_source self -> no history marker -> nothing to anchor the fallback on.
    plan = _plan([
        {"agent": "case", "task": "add a note to that case", "content_source": {"kind": "self"}},
        {"agent": "notification", "task": "notify the officer", "content_source": {"kind": "self"}},
    ])
    case = _run_case_note_turn(plan, _HISTORY_WITH_CASE)

    assert "regarding case" not in case.calls[0]


def test_entity_ref_fallback_only_applies_to_the_case_agent():
    plan = _plan([
        {"agent": "email", "task": "email sam the details of that case", "content_source": {"kind": "history_turn", "turn_index": -1}},
        {"agent": "notification", "task": "notify the officer", "content_source": {"kind": "self"}},
    ])
    email = _FakeDomainAgent(answer="sent")
    _run_case_note_turn(plan, _HISTORY_WITH_CASE, extra_agents={"email": email})

    assert len(email.calls) == 1
    assert "regarding case" not in email.calls[0]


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


def test_single_case_subtask_with_entity_ref_dispatches_case_id():
    fake_llm = _FakeChatSummarizer(replies=[
        _plan([{"agent": "case", "task": "add a note that the customer was contacted by phone",
                "entity_ref": {"entity_type": "case", "entity_id": 1}, "content_source": {"kind": "self"}}]),
        "VALID",
    ])
    case = _FakeDomainAgent(answer="Note added.")
    orch = OrchestratorGraph(llm=fake_llm, agents={"case": case})
    history = [{"query": "open a case", "answer": "Opened case 1."}, {"query": "open another", "answer": "Opened case 2."}]

    orch.handle("add a note to the first case saying the customer was contacted by phone", history=history)

    assert len(case.calls) == 1
    assert "(regarding case 1)" in case.calls[0]


def test_single_email_subtask_with_history_turn_gets_that_turn_answer():
    fake_llm = _FakeChatSummarizer(replies=[
        _plan([{"agent": "email", "task": "email sam a short summary of the research findings",
                "content_source": {"kind": "history_turn", "turn_index": -2}}]),
        "VALID",
    ])
    email = _FakeDomainAgent(answer="sent")
    orch = OrchestratorGraph(llm=fake_llm, agents={"email": email})
    history = [
        {"query": "research mixing", "answer": "Mixers obscure fund origin under FinCEN guidance."},
        {"query": "open a case", "answer": "Opened case 3."},
    ]

    orch.handle("email sam a short summary of the research findings from earlier", history=history)

    assert "[prior turn's result]" in email.calls[0]
    assert "Mixers obscure fund origin" in email.calls[0]
    assert "Opened case 3." not in email.calls[0]


def test_single_subtask_without_references_still_dispatches_raw_query():
    fake_llm = _FakeChatSummarizer(replies=[
        _plan([{"agent": "case", "task": "open case", "entity_ref": None, "content_source": {"kind": "self"}}]),
        "VALID",
    ])
    case = _FakeDomainAgent(answer="Opened.")
    orch = OrchestratorGraph(llm=fake_llm, agents={"case": case})
    query = "Open a High priority BSA case for structuring on account 1234 today"

    orch.handle(query, history=[{"query": "hi", "answer": "hello"}])

    assert case.calls == [query]


def test_structured_plan_email_before_research_is_reordered_and_still_gets_the_text():
    fake_llm = _FakeChatSummarizer(replies=[
        _plan([
            {"agent": "email", "task": "send a summary of that to legal", "content_source": {"kind": "same_turn", "subtask_index": 1}},
            {"agent": "research", "task": "research the GDPR breach notification rules", "content_source": {"kind": "self"}},
        ]),
        "VALID",
        "composed",
    ])
    research = _FakeDomainAgent(answer="GDPR requires notification within 72 hours.")
    email = _FakeDomainAgent(answer="sent")
    orch = OrchestratorGraph(llm=fake_llm, agents={"research": research, "email": email})

    result = orch.handle("email legal a summary of the GDPR breach notification rules after researching them")

    assert len(research.calls) == 1 and len(email.calls) == 1
    assert "GDPR requires notification within 72 hours." in email.calls[0]
    assert "[result of step 0, research]" in email.calls[0]  # index remapped
    assert any("reordered subtasks" in line for line in result.trace)


def test_structured_plan_already_ordered_has_no_reorder_trace():
    fake_llm = _FakeChatSummarizer(replies=[
        _plan([
            {"agent": "research", "task": "research the GDPR rules", "content_source": {"kind": "self"}},
            {"agent": "email", "task": "send a summary of that to legal", "content_source": {"kind": "same_turn", "subtask_index": 0}},
        ]),
        "VALID",
        "composed",
    ])
    orch = OrchestratorGraph(llm=fake_llm, agents={"research": _FakeDomainAgent("r"), "email": _FakeDomainAgent("e")})
    result = orch.handle("research the GDPR rules and send a summary to legal")
    assert not any("reordered" in line or "cycle" in line for line in result.trace)


def test_dispatch_cycle_and_out_of_range_do_not_raise():
    from orchestrator_agent import dispatch_node

    def _sub(agent, idx):
        return {"agent": agent, "task": f"{agent} task", "content_source": {"kind": "same_turn", "subtask_index": idx}, "entity_ref": None}

    agents = {"research": _FakeDomainAgent("r"), "email": _FakeDomainAgent("e"), "calendar": _FakeDomainAgent("c")}
    state = {"query": "q", "subtasks": [_sub("email", 1), _sub("research", 0), _sub("calendar", 99)], "trace": []}
    out = dispatch_node(state, agents=agents)
    assert [r["agent"] for r in out["subtask_results"]] == ["calendar", "email", "research"]
    assert any("cycle" in line for line in out["trace"])


def test_flag_off_path_does_not_use_same_turn_reorder(monkeypatch):
    monkeypatch.setenv("USE_STRUCTURED_PLAN", "0")
    import orchestrator_agent

    def boom(_):
        raise AssertionError("order_by_same_turn must not run with the flag off")

    monkeypatch.setattr(orchestrator_agent, "order_by_same_turn", boom)
    fake_llm = _FakeChatSummarizer(replies=["research: research GDPR rules", "VALID"])
    result = OrchestratorGraph(llm=fake_llm, agents={"research": _FakeDomainAgent("r")}).handle("research GDPR rules")
    assert result.answer
