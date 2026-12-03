"""Cross-agent robustness sweep: `.handle()` must never raise for junk,
empty, or off-topic input, or when the LLM / a local store / the search
backend / the embedder is down — it degrades to a static/template answer
instead (CLAUDE.md's "every node that calls an external dependency must
catch its failure modes" rule). Per-agent failure-mode tests live in each
agent's own test file; this file owns the *generic sweep across the whole
roster* plus the top-level Orchestrator/Planner/Verifier chain under
compound failures. All fakes, no AWS/Groq/network calls.
"""
import json
from types import SimpleNamespace

import numpy as np
import pytest

from agents import ComplianceAgentGraph
from bedrock_embeddings import BedrockEmbeddingUnavailable
from bedrock_llm import BedrockUnavailable
from calendar_agent import CalendarAgentGraph
from calendar_store import CalendarStore
from case_agent import CaseAgentGraph
from case_store import CaseStore
from document_agent import DocumentAgentGraph
from document_store import DocumentStore
from email_agent import EmailAgentGraph
from email_store import EmailStore
from groq_llm import GroqUnavailable
from notification_agent import NotificationAgentGraph
from notification_store import NotificationStore
from orchestrator_agent import MAX_PLAN_RETRIES, OrchestratorGraph
from planner_agent import NONE_AGENT, PlannerGraph
from research_agent import ResearchAgentGraph
from retriever import Chunk, Retriever
from verifier_agent import VerifierGraph
from web_search import WebSearchUnavailable


class _ChatLLM:
    """Scripted `.chat()` LLM: `replies` is a list (consumed in order, last
    one repeats) or one string; `exc` makes every call raise instead."""

    model_id = "fake-test-model"

    def __init__(self, replies="garbage that is not json", exc=None):
        self.replies = replies if isinstance(replies, list) else [replies]
        self.exc = exc
        self.calls = []

    def chat(self, system_prompt, user_message):
        self.calls.append(user_message)
        if self.exc:
            raise self.exc
        i = min(len(self.calls) - 1, len(self.replies) - 1)
        return self.replies[i]


class _DomainAgent:
    def __init__(self, answer="domain answer"):
        self.answer = answer
        self.calls = []

    def handle(self, query):
        self.calls.append(query)
        return SimpleNamespace(answer=self.answer, trace=[f"handled {query}"])


class _EmptySearcher:
    def search(self, query, max_results=None):
        return []


class _DownSearcher:
    def search(self, query, max_results=None):
        raise WebSearchUnavailable("simulated ddgs outage")


JUNK_INPUTS = [
    "",
    "   ",
    "???",
    "!!!",
    "\n\t\n",
    "a" * 3000,
    "¿Necesitamos presentar un SAR?",
    "什么是可疑活动报告",
    "<script>alert(1)</script>",
    "'; DROP TABLE cases; --",
    "what's the best pizza topping in Chicago",  # off-topic / out-of-domain
    "hello",
]

LLM_DOWN = [BedrockUnavailable("simulated"), GroqUnavailable("simulated")]


def _assert_wellformed(result):
    assert isinstance(result.answer, str) and result.answer.strip() != ""
    assert isinstance(result.trace, list) and len(result.trace) >= 1


def _local_agents(tmp_path, llm):
    return {
        "calendar": CalendarAgentGraph(llm=llm, calendar_store=CalendarStore(tmp_path / "cal.json")),
        "email": EmailAgentGraph(llm=llm, email_store=EmailStore(tmp_path / "email.json")),
        "case": CaseAgentGraph(llm=llm, case_store=CaseStore(tmp_path / "cases.json")),
        "notification": NotificationAgentGraph(
            llm=llm, notification_store=NotificationStore(tmp_path / "notif.json"), case_store=CaseStore(tmp_path / "c2.json")
        ),
        "document": DocumentAgentGraph(
            llm=llm, store=DocumentStore(tmp_path / "docs.json"), case_store=CaseStore(tmp_path / "c3.json")
        ),
    }


# --- Local-simulation agents: junk input x (LLM down | LLM returns garbage) ----


@pytest.mark.parametrize("agent_name", ["calendar", "email", "case", "notification", "document"])
@pytest.mark.parametrize("query", JUNK_INPUTS, ids=[repr(q[:20]) for q in JUNK_INPUTS])
@pytest.mark.parametrize("llm_kind", ["down_bedrock", "down_groq", "garbage"])
def test_local_agents_never_raise_on_junk_input(tmp_path, agent_name, query, llm_kind):
    if llm_kind == "down_bedrock":
        llm = _ChatLLM(exc=LLM_DOWN[0])
    elif llm_kind == "down_groq":
        llm = _ChatLLM(exc=LLM_DOWN[1])
    else:
        llm = _ChatLLM("not json at all")
    agent = _local_agents(tmp_path, llm)[agent_name]
    _assert_wellformed(agent.handle(query))


@pytest.mark.parametrize("agent_name", ["calendar", "email", "case", "notification", "document"])
def test_local_agents_hide_raw_parse_errors_from_the_answer(tmp_path, agent_name):
    llm = _ChatLLM("{definitely: [not json")
    result = _local_agents(tmp_path, llm)[agent_name].handle("do the thing")
    assert "JSONDecodeError" not in result.answer and "Traceback" not in result.answer


# --- Local-simulation agents: corrupted store file (gaps in per-agent files) -------


def _calendar_reply():
    return json.dumps({"intent": "list", "date_phrase": "2026-12-01", "start_time": "", "duration_minutes": 30,
                       "title": "", "attendees": []})


def _email_reply():
    return json.dumps({"intent": "list", "to": "", "subject": "", "body": "", "query": "", "folder": "inbox"})


def test_calendar_corrupted_store_file_degrades_not_raises(tmp_path):
    p = tmp_path / "cal.json"
    p.write_text("{not valid json!!!")
    result = CalendarAgentGraph(llm=_ChatLLM(_calendar_reply()), calendar_store=CalendarStore(p)).handle("what's on my calendar")
    _assert_wellformed(result)
    assert "calendar" in result.answer.lower()


def test_email_corrupted_store_file_degrades_not_raises(tmp_path):
    p = tmp_path / "email.json"
    p.write_text("{not valid json!!!")
    result = EmailAgentGraph(llm=_ChatLLM(_email_reply()), email_store=EmailStore(p)).handle("show my inbox")
    _assert_wellformed(result)
    assert "mail" in result.answer.lower()


def test_calendar_store_file_is_a_directory_degrades_not_raises(tmp_path):
    (tmp_path / "cal.json").mkdir()
    store = CalendarStore.__new__(CalendarStore)  # bypass ctor: path exists as a dir
    store.path = tmp_path / "cal.json"
    result = CalendarAgentGraph(llm=_ChatLLM(_calendar_reply()), calendar_store=store).handle("list events")
    _assert_wellformed(result)


# --- Research agent: ddgs failure modes + junk ------------------------------------


def test_research_whitespace_query_is_rejected_only_by_documented_value_error():
    # Documented contract: neither query nor document is a caller error.
    agent = ResearchAgentGraph(llm=_ChatLLM("x"), web_searcher=_EmptySearcher())
    with pytest.raises(ValueError):
        agent.handle()


@pytest.mark.parametrize("query", [q for q in JUNK_INPUTS if q])
@pytest.mark.parametrize("searcher", [_EmptySearcher(), _DownSearcher()], ids=["no_results", "ddgs_down"])
@pytest.mark.parametrize("llm_exc", [None, LLM_DOWN[0], LLM_DOWN[1]], ids=["llm_ok", "bedrock_down", "groq_down"])
def test_research_never_raises_on_junk_with_empty_or_failing_search(query, searcher, llm_exc):
    llm = _ChatLLM("some synthesized text", exc=llm_exc)
    _assert_wellformed(ResearchAgentGraph(llm=llm, web_searcher=searcher).handle(query=query))


def test_research_no_results_says_so_and_skips_synthesis_llm_call():
    llm = _ChatLLM("should not be used")
    result = ResearchAgentGraph(llm=llm, web_searcher=_EmptySearcher()).handle(query="obscure topic xyzzy")
    assert "No web search results" in result.answer
    assert llm.calls == []


def test_research_unparseable_document_and_dead_search_still_answers(tmp_path):
    bad = tmp_path / "notes.xyz"
    bad.write_text("data")
    result = ResearchAgentGraph(llm=_ChatLLM(exc=LLM_DOWN[0]), web_searcher=_DownSearcher()).handle(
        query="topic", document_path=str(bad)
    )
    _assert_wellformed(result)


# --- Compliance agent: retriever/embedder/KB failure --------------------------------


class _FakeSummarizer:
    model_id = "fake-test-model"

    def summarize(self, query, intent_description, evidence):
        raise BedrockUnavailable("simulated")

    def respond_ungrounded(self, query):
        raise BedrockUnavailable("simulated")


class _RaisingRetriever:
    def search(self, query, top_k=3, **_bias):
        raise BedrockEmbeddingUnavailable("simulated embedding outage")


class _VecEmbedder:
    def embed_query(self, text):
        return [1.0, 0.0]


@pytest.mark.parametrize("query", JUNK_INPUTS + ["do we need to file a SAR for a $9,500 structured deposit?"])
def test_compliance_never_raises_when_embedder_and_llm_are_both_down(query):
    agent = ComplianceAgentGraph(llm=_FakeSummarizer(), retriever=_RaisingRetriever())
    _assert_wellformed(agent.handle(query))


@pytest.mark.parametrize("query", JUNK_INPUTS)
def test_compliance_never_raises_when_llm_is_down_but_retrieval_grounds(query):
    chunks = [Chunk(chunk_id="31 CFR 1010.311#0", source_id="31 CFR 1010.311", title="Filing obligations.",
                    text="A currency transaction report shall be filed for transactions over $10,000.")]
    matrix = np.array([[1.0, 0.0]], dtype=np.float32)
    agent = ComplianceAgentGraph(llm=_FakeSummarizer(), retriever=Retriever(chunks, matrix, _VecEmbedder()))
    _assert_wellformed(agent.handle(query))


def test_compliance_missing_embeddings_index_fails_at_construction_not_in_handle(tmp_path, monkeypatch):
    # Missing KB/embeddings is a *startup* error (Retriever.build raises
    # FileNotFoundError, owned by test_retriever.py) — the graph must not
    # silently construct a retriever-less agent that fails per-query.
    monkeypatch.setattr("agents.Retriever.build", classmethod(lambda cls, *a, **k: (_ for _ in ()).throw(FileNotFoundError("no index"))))
    with pytest.raises(FileNotFoundError):
        ComplianceAgentGraph(llm=_FakeSummarizer())


# --- Planner / Verifier: junk input and failure modes --------------------------------


@pytest.mark.parametrize("query", JUNK_INPUTS)
def test_planner_llm_down_always_yields_a_plan_with_fallback_flag(query):
    result = PlannerGraph(llm=_ChatLLM(exc=LLM_DOWN[0])).handle(query)
    assert result.used_fallback is True
    assert result.subtasks == [{"agent": "compliance", "task": query}]


# The Spanish SAR question is a real regulation question; since #43 a "none"
# plan for a query naming a regulation term is overridden to compliance.
NON_REQUESTS = [q for q in JUNK_INPUTS if "SAR" not in q]


@pytest.mark.parametrize("query", NON_REQUESTS)
def test_planner_none_route_for_non_requests_is_not_a_fallback(query):
    result = PlannerGraph(llm=_ChatLLM("none: not a request")).handle(query)
    assert [s["agent"] for s in result.subtasks] == [NONE_AGENT]
    assert result.used_fallback is False


@pytest.mark.parametrize("reply", ["", "   ", "\n", "I cannot help.", "compliance", "bogus: do x", "none"])
def test_planner_garbage_replies_fall_back_or_route_none_never_raise(reply):
    result = PlannerGraph(llm=_ChatLLM(reply)).handle("something")
    assert result.subtasks and all("agent" in s and "task" in s for s in result.subtasks)


def test_planner_mixed_unknown_and_known_agents_keeps_only_known():
    result = PlannerGraph(llm=_ChatLLM("weather: rain\nemail: send Jane the report\nsms: ping")).handle("q")
    assert [s["agent"] for s in result.subtasks] == ["email"]


@pytest.mark.parametrize("reply", ["", "maybe", "VALID?? INVALID", "{}", "\x00"])
def test_verifier_garbage_reply_fails_open(reply):
    result = VerifierGraph(llm=_ChatLLM(reply)).handle("q", [{"agent": "compliance", "task": "q"}])
    assert result.valid is True


@pytest.mark.parametrize("exc", LLM_DOWN, ids=["bedrock", "groq"])
def test_verifier_llm_down_fails_open_for_both_providers(exc):
    result = VerifierGraph(llm=_ChatLLM(exc=exc)).handle("q", [{"agent": "compliance", "task": "q"}])
    assert result.valid is True and result.feedback == ""


# --- Orchestrator: compound failures, retry cap, none route, multi-part ---------------


def _orch(llm, **agents):
    agents = agents or {"compliance": _DomainAgent("C"), "email": _DomainAgent("E"), "case": _DomainAgent("K")}
    return OrchestratorGraph(llm=llm, agents=agents)


@pytest.mark.parametrize("query", JUNK_INPUTS)
def test_orchestrator_every_llm_down_still_answers_via_default_agent(query):
    compliance = _DomainAgent("fallback compliance answer")
    orch = _orch(_ChatLLM(exc=LLM_DOWN[0]), compliance=compliance, email=_DomainAgent())
    result = orch.handle(query)
    # planner fell back (used_fallback) and verifier fails open -> dispatch.
    _assert_wellformed(result)
    assert result.answer.startswith("fallback compliance answer")
    assert "temporarily unavailable" in result.answer  # issue #57: outage is surfaced
    assert compliance.calls == [query]


@pytest.mark.parametrize("query", NON_REQUESTS)
def test_orchestrator_none_route_clarifies_without_dispatch(query):
    agents = {"compliance": _DomainAgent(), "email": _DomainAgent()}
    result = _orch(_ChatLLM("none: not a request"), **agents).handle(query)
    assert "rephrase" in result.answer
    assert all(a.calls == [] for a in agents.values())


def test_orchestrator_retry_cap_makes_exactly_max_plus_one_plan_and_verify_calls():
    replies = []
    for _ in range(MAX_PLAN_RETRIES + 1):
        replies += ["compliance: a", "INVALID\nFeedback: nope"]
    llm = _ChatLLM(replies)
    compliance = _DomainAgent("A")
    result = _orch(llm, compliance=compliance, email=_DomainAgent()).handle("q")
    assert len(llm.calls) == 2 * (MAX_PLAN_RETRIES + 1)
    assert compliance.calls == ["q"] and result.answer == "A"


def test_orchestrator_retry_feedback_reaches_the_replan_call():
    llm = _ChatLLM(["compliance: a", "INVALID\nFeedback: use email instead", "email: b", "VALID"])
    email = _DomainAgent("E")
    result = _orch(llm, compliance=_DomainAgent(), email=email).handle("q")
    assert "use email instead" in llm.calls[2]
    assert email.calls == ["q"] and result.answer == "E"


def test_orchestrator_three_agent_plan_composes_and_dispatches_each_once():
    llm = _ChatLLM(["compliance: x\nemail: y\ncase: z", "VALID", "composed answer"])
    agents = {"compliance": _DomainAgent("C"), "email": _DomainAgent("E"), "case": _DomainAgent("K")}
    result = _orch(llm, **agents).handle("multi-part")
    assert result.answer == "composed answer"
    assert [a.calls for a in agents.values()] == [["x"], ["y"], ["z"]]


def test_orchestrator_composer_down_concatenates_all_three_answers():
    class _ComposeDown(_ChatLLM):
        def chat(self, system_prompt, user_message):
            if len(self.calls) >= 2:
                self.calls.append(user_message)
                raise BedrockUnavailable("simulated")
            return super().chat(system_prompt, user_message)

    llm = _ComposeDown(["compliance: x\nemail: y\ncase: z", "VALID"])
    result = _orch(llm).handle("multi-part")
    assert "[compliance] C" in result.answer and "[email] E" in result.answer and "[case] K" in result.answer


def test_orchestrator_vague_later_subtask_gets_context_in_multi_part_query():
    llm = _ChatLLM(["case: open a high priority BSA case\nnotification: notify them it is done", "VALID", "composed"])
    notif = _DomainAgent("N")
    _orch(llm, case=_DomainAgent("K"), notification=notif).handle("open a case and notify them")
    assert "open a high priority BSA case" in notif.calls[0]


def test_orchestrator_domain_agent_exception_is_contained():
    class _Boom:
        def handle(self, query):
            raise RuntimeError("simulated domain agent crash")

    llm = _ChatLLM(["compliance: a", "VALID"])
    result = _orch(llm, compliance=_Boom(), email=_DomainAgent()).handle("q")
    _assert_wellformed(result)
    assert "unexpected error" in result.answer
    assert any("degraded to error answer" in line for line in result.trace)


def test_orchestrator_one_crashing_agent_does_not_lose_the_others():
    class _Boom:
        def handle(self, query):
            raise RuntimeError("simulated domain agent crash")

    llm = _ChatLLM(["compliance: a\nemail: b", "VALID", "composed"])
    result = _orch(llm, compliance=_Boom(), email=_DomainAgent("EMAIL-OK")).handle("q")
    _assert_wellformed(result)
    assert result.answer
