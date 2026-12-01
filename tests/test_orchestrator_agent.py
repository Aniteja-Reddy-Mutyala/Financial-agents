"""Full-graph integration tests for OrchestratorGraph (the top-level
Orchestrator -> Planner -> domain agents -> Orchestrator flow in
src/orchestrator_agent.py) with a fake LLM and fake domain agents — no
real AWS/LLM/network calls. Tests the graph's PLUMBING (the
single-agent-dispatch-no-extra-LLM-call shortcut, multi-agent
composition, fallback on planner/composer LLM failure), not real
planning quality. The planner's own parsing/fallback rules are owned by
test_planner_agent.py now that planner_node/_parse_plan live in their
own src/planner_agent.py module. Mirrors
test_agents_integration.py/test_research_agent.py's pattern.
"""
import pytest

from bedrock_llm import BedrockUnavailable
from orchestrator_agent import OrchestratorGraph, _default_llm
from planner_agent import DEFAULT_AGENT


class _FakeChatSummarizer:
    """Stands in for BedrockSummarizer/GroqSummarizer — same .chat()
    interface, no network."""

    model_id = "fake-test-model"

    def __init__(self, replies=None):
        self.replies = replies
        self.calls = []
        self._call_index = 0

    def chat(self, system_prompt, user_message):
        self.calls.append({"system_prompt": system_prompt, "user_message": user_message})
        if isinstance(self.replies, list):
            reply = self.replies[self._call_index]
            self._call_index += 1
            return reply
        return self.replies or "fake plan or composition"


class _FailingChatSummarizer:
    model_id = "fake-test-model"

    def __init__(self, exc):
        self.exc = exc
        self.calls = []

    def chat(self, system_prompt, user_message):
        self.calls.append({"system_prompt": system_prompt, "user_message": user_message})
        raise self.exc


class _FakeDomainAgent:
    """Stands in for ComplianceAgentGraph/ResearchAgentGraph — same
    .handle(query) -> SimpleNamespace(answer=..., trace=...) interface."""

    def __init__(self, answer="fake agent answer"):
        self.answer = answer
        self.calls = []

    def handle(self, query):
        from types import SimpleNamespace

        self.calls.append(query)
        return SimpleNamespace(answer=self.answer, trace=[f"handled '{query}'"])


# --- Single-agent dispatch ------------------------------------------------


def test_single_agent_plan_forwards_its_answer_with_no_composer_llm_call():
    fake_llm = _FakeChatSummarizer(replies=["compliance: do we need a SAR", "VALID"])
    fake_compliance = _FakeDomainAgent(answer="You need to file a SAR because...")
    fake_research = _FakeDomainAgent(answer="should not be called")
    orch = OrchestratorGraph(llm=fake_llm, agents={"compliance": fake_compliance, "research": fake_research})

    result = orch.handle("do we need a SAR")

    assert fake_compliance.calls == ["do we need a SAR"]
    assert fake_research.calls == []
    # Only the planner + verifier calls — compose_node must skip the LLM
    # entirely when there's exactly one subtask result.
    assert len(fake_llm.calls) == 2
    assert result.answer == "You need to file a SAR because..."
    assert any("single agent (compliance)" in line for line in result.trace)


# --- Multi-agent dispatch + composition -----------------------------------


def test_multi_agent_plan_dispatches_to_each_and_composes_via_llm():
    fake_llm = _FakeChatSummarizer(replies=[
        "compliance: do we need a SAR\nresearch: Kubernetes security",
        "VALID",
        "A single composed answer covering both.",
    ])
    fake_compliance = _FakeDomainAgent(answer="SAR answer")
    fake_research = _FakeDomainAgent(answer="Kubernetes answer")
    orch = OrchestratorGraph(llm=fake_llm, agents={"compliance": fake_compliance, "research": fake_research})

    result = orch.handle("do we need a SAR, and look up Kubernetes security")

    assert fake_compliance.calls == ["do we need a SAR"]
    assert fake_research.calls == ["Kubernetes security"]
    assert len(fake_llm.calls) == 3
    assert result.answer == "A single composed answer covering both."
    assert any("dispatched to compliance" in line for line in result.trace)
    assert any("dispatched to research" in line for line in result.trace)


def test_composer_llm_failure_falls_back_to_concatenating_agent_answers():
    fake_llm = _FakeChatSummarizer(replies="compliance: a\nresearch: b")
    # Swap the second .chat() call (compose) to fail — simplest is a
    # dedicated fake whose first call succeeds then raises.
    class _PlanThenFailSummarizer:
        model_id = "fake-test-model"
        calls = []

        def chat(self, system_prompt, user_message):
            self.calls.append(user_message)
            if len(self.calls) == 1:
                return "compliance: a\nresearch: b"
            raise BedrockUnavailable("simulated outage")

    fake_llm = _PlanThenFailSummarizer()
    fake_compliance = _FakeDomainAgent(answer="Compliance answer")
    fake_research = _FakeDomainAgent(answer="Research answer")
    orch = OrchestratorGraph(llm=fake_llm, agents={"compliance": fake_compliance, "research": fake_research})

    result = orch.handle("a and b")

    assert "Compliance answer" in result.answer
    assert "Research answer" in result.answer
    assert any("LLM unavailable" in line for line in result.trace)


# --- Verifier retry loop ----------------------------------------------------


def test_verifier_rejects_once_then_accepts_on_retry():
    fake_llm = _FakeChatSummarizer(replies=[
        "compliance: wrong subtask",  # plan #1
        "INVALID\nFeedback: should route to research instead",  # verify #1
        "research: Kubernetes security",  # plan #2 (retry)
        "VALID",  # verify #2
    ])
    fake_compliance = _FakeDomainAgent(answer="should not be called")
    fake_research = _FakeDomainAgent(answer="Kubernetes answer")
    orch = OrchestratorGraph(llm=fake_llm, agents={"compliance": fake_compliance, "research": fake_research})

    result = orch.handle("look up Kubernetes security")

    assert fake_compliance.calls == []
    assert fake_research.calls == ["Kubernetes security"]
    assert len(fake_llm.calls) == 4
    # The retried planner call must include the verifier's feedback.
    assert "should route to research instead" in fake_llm.calls[2]["user_message"]
    assert any("plan rejected" in line for line in result.trace)
    assert result.answer == "Kubernetes answer"


def test_verifier_rejects_every_time_proceeds_anyway_after_max_retries():
    fake_llm = _FakeChatSummarizer(replies=[
        "compliance: a",  # plan #1
        "INVALID\nFeedback: no good",  # verify #1
        "compliance: a",  # plan #2 (retry 1)
        "INVALID\nFeedback: still no good",  # verify #2
        "compliance: a",  # plan #3 (retry 2 == MAX_PLAN_RETRIES)
        "INVALID\nFeedback: still no good",  # verify #3
    ])
    fake_compliance = _FakeDomainAgent(answer="Compliance answer")
    orch = OrchestratorGraph(llm=fake_llm, agents={"compliance": fake_compliance, "research": _FakeDomainAgent()})

    result = orch.handle("some query")

    assert fake_compliance.calls == ["a"]
    assert len(fake_llm.calls) == 6
    assert result.answer == "Compliance answer"
    assert any("proceeding with unverified plan after 2 retries" in line for line in result.trace)


def test_verifier_llm_failure_fails_open_with_no_retry():
    from bedrock_llm import BedrockUnavailable

    class _PlanThenVerifierFailSummarizer:
        model_id = "fake-test-model"

        def __init__(self):
            self.calls = []

        def chat(self, system_prompt, user_message):
            self.calls.append(user_message)
            if len(self.calls) == 1:
                return "compliance: do we need a SAR"
            raise BedrockUnavailable("simulated verifier outage")

    fake_llm = _PlanThenVerifierFailSummarizer()
    fake_compliance = _FakeDomainAgent(answer="Compliance answer")
    orch = OrchestratorGraph(llm=fake_llm, agents={"compliance": fake_compliance, "research": _FakeDomainAgent()})

    result = orch.handle("do we need a SAR")

    assert fake_compliance.calls == ["do we need a SAR"]
    assert len(fake_llm.calls) == 2
    assert result.answer == "Compliance answer"
    assert not any("plan rejected" in line for line in result.trace)


# --- Planner fallback ------------------------------------------------------


def test_planner_llm_failure_falls_back_to_default_agent_with_full_query():
    fake_llm = _FailingChatSummarizer(exc=BedrockUnavailable("simulated outage"))
    fake_compliance = _FakeDomainAgent(answer="Compliance answer")
    fake_research = _FakeDomainAgent(answer="should not be called")
    orch = OrchestratorGraph(llm=fake_llm, agents={"compliance": fake_compliance, "research": fake_research})

    result = orch.handle("some ambiguous query")

    assert fake_compliance.calls == ["some ambiguous query"]
    assert fake_research.calls == []
    assert result.answer == "Compliance answer"


def test_planner_output_that_parses_to_no_known_agent_falls_back_to_default_agent():
    fake_llm = _FakeChatSummarizer(replies="not a valid plan line at all")
    fake_compliance = _FakeDomainAgent(answer="Compliance answer")
    orch = OrchestratorGraph(llm=fake_llm, agents={"compliance": fake_compliance, "research": _FakeDomainAgent()})

    result = orch.handle("some query")

    assert fake_compliance.calls == ["some query"]
    assert result.answer == "Compliance answer"


def test_default_agent_is_compliance():
    assert DEFAULT_AGENT == "compliance"


# --- "none" route (non-request input, GitHub issue #9) ---------------------


def test_none_plan_answers_with_clarification_with_no_dispatch_or_llm_compose():
    fake_llm = _FakeChatSummarizer(replies=["none: just punctuation, not a request", "VALID"])
    fake_compliance = _FakeDomainAgent(answer="should not be called")
    fake_research = _FakeDomainAgent(answer="should not be called")
    orch = OrchestratorGraph(llm=fake_llm, agents={"compliance": fake_compliance, "research": fake_research})

    result = orch.handle("!!!")

    assert fake_compliance.calls == []
    assert fake_research.calls == []
    # Only the planner call — verify_node skips its LLM call for a
    # "none" plan, and clarify_node/compose never run an LLM call either.
    assert len(fake_llm.calls) == 1
    assert "rephrase" in result.answer
    assert any("routes to no agent" in line for line in result.trace)


def test_verifier_rejects_hopeless_fallback_plan_every_time_answers_with_clarification():
    # Mirrors test_verifier_rejects_every_time_proceeds_anyway_after_max_retries,
    # but here the planner's own output never parses into any known
    # agent on any attempt (a persistent used_fallback=True DEFAULT_AGENT
    # guess, not a deliberate plan) — the orchestrator must not fail
    # open to a billed Compliance dispatch in this case (GitHub issue #9).
    fake_llm = _FakeChatSummarizer(replies=[
        "gibberish, not a valid plan line",  # plan #1 -> falls back to compliance
        "INVALID\nFeedback: this isn't a real request",  # verify #1
        "gibberish, not a valid plan line",  # plan #2 (retry 1) -> falls back again
        "INVALID\nFeedback: still not a real request",  # verify #2
        "gibberish, not a valid plan line",  # plan #3 (retry 2 == MAX_PLAN_RETRIES)
        "INVALID\nFeedback: still not a real request",  # verify #3
    ])
    fake_compliance = _FakeDomainAgent(answer="should not be called")
    orch = OrchestratorGraph(llm=fake_llm, agents={"compliance": fake_compliance, "research": _FakeDomainAgent()})

    result = orch.handle("!!!")

    assert fake_compliance.calls == []
    assert len(fake_llm.calls) == 6
    assert "rephrase" in result.answer
    assert any("routes to no agent" in line for line in result.trace)


def test_verifier_rejects_a_deliberate_plan_every_time_still_fails_open_to_dispatch():
    # Contrast with the hopeless-fallback case above: a real, deliberate
    # plan the Verifier simply disagrees with every time (used_fallback
    # stays False) must keep failing open to dispatch, unchanged —
    # same scenario as test_verifier_rejects_every_time_proceeds_anyway_after_max_retries.
    fake_llm = _FakeChatSummarizer(replies=[
        "compliance: a",  # plan #1
        "INVALID\nFeedback: no good",  # verify #1
        "compliance: a",  # plan #2 (retry 1)
        "INVALID\nFeedback: still no good",  # verify #2
        "compliance: a",  # plan #3 (retry 2 == MAX_PLAN_RETRIES)
        "INVALID\nFeedback: still no good",  # verify #3
    ])
    fake_compliance = _FakeDomainAgent(answer="Compliance answer")
    orch = OrchestratorGraph(llm=fake_llm, agents={"compliance": fake_compliance, "research": _FakeDomainAgent()})

    result = orch.handle("some query")

    assert fake_compliance.calls == ["a"]
    assert result.answer == "Compliance answer"
    assert any("proceeding with unverified plan after 2 retries" in line for line in result.trace)


# --- Default agents get the orchestrator's own llm, not their own _default_llm() ---


def test_default_agents_are_built_with_the_orchestrators_llm(monkeypatch):
    # Regression test for a real bug caught by manually testing the
    # Streamlit page: the default compliance/research/calendar/email/case/notification/document
    # agents must be constructed with this orchestrator's own `llm`,
    # not left to call their own _default_llm() (which reads
    # LLM_PROVIDER from the process env and would silently ignore a
    # `llm=` override like the UI toggle). Monkeypatches the four
    # classes orchestrator_agent.py imports them as, so no real
    # Retriever/AWS client/calendar or mailbox file gets built.
    import orchestrator_agent

    captured = {}

    class _FakeComplianceGraph:
        def __init__(self, llm=None):
            captured["compliance_llm"] = llm

    class _FakeResearchGraph:
        def __init__(self, llm=None):
            captured["research_llm"] = llm

    class _FakeCalendarGraph:
        def __init__(self, llm=None):
            captured["calendar_llm"] = llm

    class _FakeCaseGraph:
        def __init__(self, llm=None):
            captured["case_llm"] = llm

    class _FakeNotificationGraph:
        def __init__(self, llm=None):
            captured["notification_llm"] = llm

    class _FakeDocumentGraph:
        def __init__(self, llm=None):
            captured["document_llm"] = llm

    class _FakeEmailGraph:
        def __init__(self, llm=None):
            captured["email_llm"] = llm

    monkeypatch.setattr(orchestrator_agent, "ComplianceAgentGraph", _FakeComplianceGraph)
    monkeypatch.setattr(orchestrator_agent, "ResearchAgentGraph", _FakeResearchGraph)
    monkeypatch.setattr(orchestrator_agent, "CalendarAgentGraph", _FakeCalendarGraph)
    monkeypatch.setattr(orchestrator_agent, "EmailAgentGraph", _FakeEmailGraph)
    monkeypatch.setattr(orchestrator_agent, "CaseAgentGraph", _FakeCaseGraph)
    monkeypatch.setattr(orchestrator_agent, "NotificationAgentGraph", _FakeNotificationGraph)
    monkeypatch.setattr(orchestrator_agent, "DocumentAgentGraph", _FakeDocumentGraph)

    fake_llm = _FakeChatSummarizer()
    orchestrator_agent.OrchestratorGraph(llm=fake_llm)

    assert captured["compliance_llm"] is fake_llm
    assert captured["research_llm"] is fake_llm
    assert captured["calendar_llm"] is fake_llm
    assert captured["email_llm"] is fake_llm
    assert captured["case_llm"] is fake_llm
    assert captured["notification_llm"] is fake_llm
    assert captured["document_llm"] is fake_llm


def test_default_planner_is_built_with_the_orchestrators_llm_and_agent_keys():
    # Same reasoning as the domain-agent regression test above, applied
    # to the default PlannerGraph: it must be built with this
    # orchestrator's own llm and agents.keys(), not left to resolve its
    # own defaults, so the UI provider toggle and a custom `agents=`
    # dict both actually reach planning.
    fake_llm = _FakeChatSummarizer()
    fake_compliance = _FakeDomainAgent()
    fake_research = _FakeDomainAgent()
    orch = OrchestratorGraph(llm=fake_llm, agents={"compliance": fake_compliance, "research": fake_research})

    assert orch.planner.llm is fake_llm
    assert set(orch.planner.available_agents) == {"compliance", "research"}


# --- Provider selection (mirrors test_research_agent.py's _default_llm coverage) ---


def test_default_llm_is_bedrock_when_unset(monkeypatch):
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    from bedrock_llm import BedrockSummarizer

    assert isinstance(_default_llm(), BedrockSummarizer)


def test_default_llm_is_groq_when_set(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "groq")
    from groq_llm import GroqSummarizer

    assert isinstance(_default_llm(), GroqSummarizer)


def test_default_llm_raises_on_unknown_provider(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "something-else")
    with pytest.raises(ValueError):
        _default_llm()


# --- Langfuse tracing wiring (opt-in, additive) -----------------------------
# Core get_langfuse_handler() behavior is covered by test_agent_common.py;
# this confirms OrchestratorGraph actually uses it.


def test_handle_passes_langfuse_callback_when_configured(monkeypatch, fake_langfuse):
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk-test")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk-test")

    fake_compliance = _FakeDomainAgent(answer="SAR answer")
    orch = OrchestratorGraph(llm=_FakeChatSummarizer(), agents={"compliance": fake_compliance})
    assert isinstance(orch.langfuse_handler, fake_langfuse.handler_cls)

    captured = {}

    def _fake_invoke(state, config=None):
        captured["config"] = config
        return {"answer": "the final answer", "trace": []}

    orch.app.invoke = _fake_invoke
    orch.handle("do we need to file a SAR")
    assert captured["config"] == {"callbacks": [orch.langfuse_handler]}
    assert fake_langfuse.calls == [
        {"type": "propagate_attributes", "trace_name": "OrchestratorGraph", "tags": ["orchestrator"]},
        {
            "type": "span_open",
            "as_type": "span",
            "name": "OrchestratorGraph",
            "input": {"query": "do we need to file a SAR"},
            "model": None,
        },
        {"type": "span_update", "output": {"answer": "the final answer"}, "usage_details": None},
    ]


# --- Vague later-subtask context (issue #12) --------------------------------


@pytest.mark.parametrize("task,vague", [
    ("notify the compliance officer that it's done", True),
    ("email Jane about this", True),
    ("notify the compliance officer that document 1 was approved", False),
    ("notify the compliance officer that case 6 was closed, it is resolved", False),  # has an id
    ("close case 6, the review is finished", False),
])
def test_is_vague_detects_pronoun_only_subtasks(task, vague):
    from orchestrator_agent import _is_vague

    assert _is_vague(task) is vague


def test_vague_later_subtask_gets_earlier_subtasks_as_context():
    fake_llm = _FakeChatSummarizer(replies=[
        "document: approve document 1 with notes: log verified\n"
        "notification: notify the compliance officer that it's done",
        "VALID",
        "composed",
    ])
    doc = _FakeDomainAgent(answer="approved")
    notif = _FakeDomainAgent(answer="sent")
    orch = OrchestratorGraph(llm=fake_llm, agents={"document": doc, "notification": notif})

    result = orch.handle("approve document 1 with notes: log verified, and notify the compliance officer that it's done")

    assert doc.calls == ["approve document 1 with notes: log verified"]  # first subtask never rewritten
    assert notif.calls == [
        "notify the compliance officer that it's done (\"it\" refers to the outcome of this other request: approve document 1 with notes: log verified)"
    ]
    assert any("vague subtask for notification" in line for line in result.trace)


def test_self_contained_later_subtask_is_dispatched_unchanged():
    fake_llm = _FakeChatSummarizer(replies=[
        "document: approve document 1\nnotification: notify the compliance officer that document 1 was approved",
        "VALID",
        "composed",
    ])
    doc = _FakeDomainAgent()
    notif = _FakeDomainAgent()
    orch = OrchestratorGraph(llm=fake_llm, agents={"document": doc, "notification": notif})

    orch.handle("approve document 1 and notify the compliance officer")

    assert notif.calls == ["notify the compliance officer that document 1 was approved"]


def test_single_vague_subtask_is_not_given_context():
    from orchestrator_agent import _with_context

    assert _with_context("notify the compliance officer that it's done", []) == "notify the compliance officer that it's done"
