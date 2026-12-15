"""Tests for VerifierGraph (the top-level Verifier agent in
src/verifier_agent.py) with a fake LLM — no real AWS/LLM/network
calls. Owns _parse_verification's parsing rules, verify_node's
LLM-failure fail-open fallback, and VerifierGraph.handle's return
shape (including valid/feedback), mirroring test_planner_agent.py's
pattern.
"""
import pytest

from planner_agent import NONE_AGENT
from verifier_agent import VerifierGraph, _default_llm, _parse_verification


class _FakeChatSummarizer:
    """Stands in for BedrockSummarizer/GroqSummarizer — same .chat()
    interface, no network."""

    model_id = "fake-test-model"

    def __init__(self, replies=None):
        self.replies = replies
        self.calls = []

    def chat(self, system_prompt, user_message):
        self.calls.append({"system_prompt": system_prompt, "user_message": user_message})
        return self.replies or "VALID"


class _FailingChatSummarizer:
    model_id = "fake-test-model"

    def __init__(self, exc):
        self.exc = exc
        self.calls = []

    def chat(self, system_prompt, user_message):
        self.calls.append({"system_prompt": system_prompt, "user_message": user_message})
        raise self.exc


# --- _parse_verification --------------------------------------------------


def test_parse_verification_valid():
    assert _parse_verification("VALID") == (True, "")


def test_parse_verification_valid_is_case_insensitive():
    assert _parse_verification("valid") == (True, "")


def test_parse_verification_invalid_extracts_feedback():
    raw = "INVALID\nFeedback: the research subtask should go to compliance instead"
    valid, feedback = _parse_verification(raw)
    assert valid is False
    assert feedback == "the research subtask should go to compliance instead"


def test_parse_verification_invalid_is_case_insensitive():
    raw = "invalid\nfeedback: fix it"
    valid, feedback = _parse_verification(raw)
    assert valid is False
    assert feedback == "fix it"


def test_parse_verification_invalid_with_no_feedback_line_defaults_to_empty():
    valid, feedback = _parse_verification("INVALID")
    assert valid is False
    assert feedback == ""


def test_parse_verification_unparseable_reply_fails_open_as_valid():
    assert _parse_verification("something unexpected") == (True, "")


def test_parse_verification_empty_reply_fails_open_as_valid():
    assert _parse_verification("") == (True, "")


# --- verify_node / VerifierGraph.handle -----------------------------------


def test_handle_returns_valid_verdict():
    fake_llm = _FakeChatSummarizer(replies="VALID")
    verifier = VerifierGraph(llm=fake_llm, available_agents=["compliance", "research"])

    result = verifier.handle("some query", [{"agent": "compliance", "task": "some query"}])

    assert result.valid is True
    assert result.feedback == ""
    assert result.answer == "VALID"
    assert any("verdict -> VALID" in line for line in result.trace)


def test_handle_returns_invalid_verdict_with_feedback():
    fake_llm = _FakeChatSummarizer(replies="INVALID\nFeedback: wrong agent assigned")
    verifier = VerifierGraph(llm=fake_llm, available_agents=["compliance", "research"])

    result = verifier.handle("some query", [{"agent": "research", "task": "some query"}])

    assert result.valid is False
    assert result.feedback == "wrong agent assigned"
    assert result.answer == "INVALID: wrong agent assigned"


def test_handle_fails_open_on_llm_failure():
    from bedrock_llm import BedrockUnavailable

    fake_llm = _FailingChatSummarizer(exc=BedrockUnavailable("simulated outage"))
    verifier = VerifierGraph(llm=fake_llm, available_agents=["compliance", "research"])

    result = verifier.handle("some query", [{"agent": "compliance", "task": "some query"}])

    assert result.valid is True
    assert result.feedback == ""
    assert any("LLM unavailable" in line for line in result.trace)


def test_handle_treats_none_route_as_valid_without_an_llm_call():
    fake_llm = _FakeChatSummarizer(replies="VALID")
    verifier = VerifierGraph(llm=fake_llm, available_agents=["compliance", "research"])

    result = verifier.handle("!!!", [{"agent": NONE_AGENT, "task": "not a genuine request"}])

    assert result.valid is True
    assert result.feedback == ""
    assert result.answer == "VALID"
    assert fake_llm.calls == []
    assert any("routes to no agent" in line for line in result.trace)


_TXN_QUERY = "4 transactions each of 5000 usd over 2 days. What should I do?"


def test_handle_skips_llm_for_a_transaction_report_routed_whole_to_compliance():
    # Measured: the LLM verifier rejected this plan ~100%, and the retry lost
    # the transaction details and added an unrequested case/document agent.
    fake_llm = _FakeChatSummarizer(replies="INVALID\nFeedback: add a calendar agent")
    verifier = VerifierGraph(llm=fake_llm, available_agents=["compliance", "case", "calendar"])

    result = verifier.handle(_TXN_QUERY, [{"agent": "compliance", "task": _TXN_QUERY}])

    assert result.valid is True
    assert fake_llm.calls == []
    assert any("valid by definition" in line for line in result.trace)


@pytest.mark.parametrize(
    "query, subtasks",
    [
        # no transaction + amount in the query: still judged by the LLM
        ("what is the CTR threshold?", [{"agent": "compliance", "task": "what is the CTR threshold?"}]),
        # a multi-part plan is still judged by the LLM
        (_TXN_QUERY, [{"agent": "compliance", "task": _TXN_QUERY}, {"agent": "case", "task": "open a case"}]),
        # a transaction report routed somewhere else is still judged
        (_TXN_QUERY, [{"agent": "research", "task": _TXN_QUERY}]),
    ],
)
def test_handle_still_calls_llm_outside_the_transaction_shortcut(query, subtasks):
    fake_llm = _FakeChatSummarizer(replies="INVALID\nFeedback: nope")
    verifier = VerifierGraph(llm=fake_llm, available_agents=["compliance", "case", "research"])

    result = verifier.handle(query, subtasks)

    assert result.valid is False
    assert len(fake_llm.calls) == 1


_DOC_STATUS_QUERY = "Is the PHI disclosure log still pending review?"


@pytest.mark.parametrize(
    "query",
    [_DOC_STATUS_QUERY, "Is the Q3 audit trail sign-off done?", "Find reviews about the SOX section 404 control testing"],
)
def test_handle_skips_llm_for_a_document_status_lookup_routed_whole_to_document(query):
    # Issue #27: the LLM verifier sometimes rejected this plan, and the retry
    # could land on compliance instead of a tracker lookup.
    fake_llm = _FakeChatSummarizer(replies="INVALID\nFeedback: use compliance")
    verifier = VerifierGraph(llm=fake_llm, available_agents=["compliance", "document"])

    result = verifier.handle(query, [{"agent": "document", "task": query, "read_only": True}])

    assert result.valid is True
    assert fake_llm.calls == []
    assert any("valid by definition" in line for line in result.trace)


@pytest.mark.parametrize(
    "query, subtasks",
    [
        # no status-lookup cue: still judged by the LLM
        ("submit the HIPAA access log for review", [{"agent": "document", "task": "submit the log"}]),
        # status lookup routed elsewhere: still judged
        (_DOC_STATUS_QUERY, [{"agent": "compliance", "task": _DOC_STATUS_QUERY}]),
        # multi-part plan: still judged
        (_DOC_STATUS_QUERY, [{"agent": "document", "task": "status"}, {"agent": "email", "task": "send"}]),
    ],
)
def test_handle_still_calls_llm_outside_the_document_status_shortcut(query, subtasks):
    fake_llm = _FakeChatSummarizer(replies="INVALID\nFeedback: nope")
    verifier = VerifierGraph(llm=fake_llm, available_agents=["compliance", "document", "email"])

    result = verifier.handle(query, subtasks)

    assert result.valid is False
    assert len(fake_llm.calls) == 1


def test_available_agents_defaults_when_not_given():
    verifier = VerifierGraph(llm=_FakeChatSummarizer())
    assert verifier.available_agents == ["compliance", "research", "calendar", "email", "case", "notification", "document", "help"]


# --- Provider selection (mirrors test_planner_agent.py's _default_llm coverage) ---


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


def test_handle_passes_langfuse_callback_when_configured(monkeypatch, fake_langfuse):
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk-test")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk-test")

    verifier = VerifierGraph(llm=_FakeChatSummarizer(), available_agents=["compliance", "research"])
    assert isinstance(verifier.langfuse_handler, fake_langfuse.handler_cls)

    captured = {}

    def _fake_invoke(state, config=None):
        captured["config"] = config
        return {"answer": "VALID", "valid": True, "feedback": "", "trace": []}

    verifier.app.invoke = _fake_invoke
    verifier.handle("do we need to file a SAR", [{"agent": "compliance", "task": "do we need to file a SAR"}])
    assert captured["config"] == {"callbacks": [verifier.langfuse_handler]}
    assert fake_langfuse.calls == [
        {
            "type": "propagate_attributes",
            "trace_name": "VerifierGraph",
            "tags": ["verifier"],
        },
        {
            "type": "span_open",
            "as_type": "span",
            "name": "VerifierGraph",
            "input": {
                "query": "do we need to file a SAR",
                "subtasks": [{"agent": "compliance", "task": "do we need to file a SAR"}],
            },
            "model": None,
        },
        {"type": "span_update", "output": {"answer": "VALID"}, "usage_details": None},
    ]


# --- Document status lookups are valid document tasks (issue #27) --------


def test_verifier_prompt_states_status_lookups_are_valid_document_tasks():
    from verifier_prompts import VERIFIER_SYSTEM_PROMPT

    assert "status of a document review" in VERIFIER_SYSTEM_PROMPT
    assert "valid document task" in VERIFIER_SYSTEM_PROMPT


def test_verifier_graph_sends_status_lookup_line_to_llm():
    fake = _FakeChatSummarizer()
    VerifierGraph(llm=fake).handle("q", [{"agent": "document", "task": "status of the review"}])
    assert "valid document task" in fake.calls[0]["system_prompt"]


def test_verifier_message_includes_history_when_given():
    from verifier_prompts import build_verifier_message

    plan = [{"agent": "notification", "task": "ack notification 2"}]
    msg = build_verifier_message("ack it", plan, ["notification"], [{"query": "notify officer", "answer": "Notification 2 sent"}])
    assert "Notification 2 sent" in msg
    assert "Recent conversation" not in build_verifier_message("q", plan, ["notification"])


# --- #43 follow-up: regulatory-concept question routed whole to compliance --------


@pytest.mark.parametrize("q", ["ctr vs sar difference", "aml program pillars", "sox 404 vs 302 difference"])
def test_regulatory_concept_plan_to_compliance_is_valid_without_an_llm_call(q):
    llm = _FakeChatSummarizer(replies="INVALID\nFeedback: assign to research")
    result = VerifierGraph(llm=llm).handle(q, [{"agent": "compliance", "task": q}])
    assert result.valid is True and llm.calls == []


@pytest.mark.parametrize("q", ["python vs rust performance difference", "look up aml program pillars news with sources"])
def test_non_regulatory_or_web_cued_concept_plan_still_goes_to_the_llm(q):
    llm = _FakeChatSummarizer(replies="INVALID\nFeedback: assign to research")
    result = VerifierGraph(llm=llm).handle(q, [{"agent": "compliance", "task": q}])
    assert result.valid is False


# --- disclosure request (law_enforcement / legal_process) routed whole to compliance -----


def _disclosure_plan(query, kind="law_enforcement", evidence=None):
    return [{"agent": "compliance", "task": query, "fact_kind": kind, "fact_evidence": evidence or query}]


@pytest.mark.parametrize("kind", ["law_enforcement", "legal_process"])
def test_validated_disclosure_plan_is_valid_without_an_llm_call(kind):
    q = "police asked us for a patient's records after a car crash"
    llm = _FakeChatSummarizer(replies="INVALID\nFeedback: add document and notification")
    result = VerifierGraph(llm=llm).handle(q, _disclosure_plan(q, kind))
    assert result.valid is True and llm.calls == []
    assert any("disclosure request" in line for line in result.trace)


@pytest.mark.parametrize("q", [
    "police asked us for a patient's records, open a case for it and notify the privacy officer",
    "What does HIPAA say about releasing records to police, and schedule a meeting with legal tomorrow at 3pm",
])
def test_disclosure_plan_with_a_write_action_cue_still_goes_to_the_llm(q):
    llm = _FakeChatSummarizer(replies="INVALID\nFeedback: add case")
    assert VerifierGraph(llm=llm).handle(q, _disclosure_plan(q)).valid is False and len(llm.calls) == 1


def test_disclosure_plan_with_an_unsupported_quote_or_other_kind_or_extra_agent_still_goes_to_the_llm():
    q = "police asked us for a patient's records after a car crash"
    bad = [
        _disclosure_plan(q, evidence="a quote the user never wrote"),
        _disclosure_plan(q, kind="retention"),
        _disclosure_plan(q) + [{"agent": "document", "task": "find the records"}],
        [{"agent": "research", "task": q, "fact_kind": "law_enforcement", "fact_evidence": q}],
    ]
    for plan in bad:
        llm = _FakeChatSummarizer(replies="INVALID\nFeedback: x")
        assert VerifierGraph(llm=llm).handle(q, plan).valid is False and len(llm.calls) == 1


def test_is_whole_disclosure_question_never_raises_on_malformed_input():
    from verifier_agent import is_whole_disclosure_question
    assert is_whole_disclosure_question(None, None) is False
    assert is_whole_disclosure_question("q", [None]) is False


# --- GitHub #111: patient-record accountability question routed whole to compliance ------


def test_security_record_plan_to_compliance_is_valid_without_an_llm_call():
    q = "How do we prove who changed an entry in a patient's online file?"
    llm = _FakeChatSummarizer(replies="INVALID\nFeedback: assign to research")
    result = VerifierGraph(llm=llm).handle(q, [{"agent": "compliance", "task": q}])
    assert result.valid is True and llm.calls == []


def test_web_cued_patient_record_plan_still_goes_to_the_llm():
    q = "Which vendors sell tools that track who viewed a patient's online file?"
    llm = _FakeChatSummarizer(replies="INVALID\nFeedback: assign to research")
    result = VerifierGraph(llm=llm).handle(q, [{"agent": "compliance", "task": q}])
    assert result.valid is False
