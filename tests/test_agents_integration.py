"""Full-graph integration tests with a fake LLM and a fake retriever/embedder
(no AWS calls, no cost) — these test the graph's PLUMBING (routing, citation
passthrough, Bedrock-failure fallback, crash-resistance), not real domain
relevance. Real relevance (e.g. "does this query actually find 31 CFR
1010.311 out of the real KB") requires a real Bedrock embedding call, so
those checks live in tests/test_live_rag.py instead, gated the same way as
test_live_bedrock.py.
"""
import pytest

from agents import ComplianceAgentGraph, _default_llm
from bedrock_llm import BedrockSummarizer
from groq_llm import GroqSummarizer
from retriever import Chunk, Retriever


class _FakeSummarizer:
    """Stands in for BedrockSummarizer — same interface, no network."""

    model_id = "fake-test-model"

    def __init__(self, reply="This is a fake generated answer."):
        self.reply = reply
        self.calls = []

    def summarize(self, query, intent_description, evidence):
        self.calls.append({"query": query, "intent_description": intent_description, "evidence": evidence})
        return self.reply

    def respond_ungrounded(self, query):
        self.calls.append({"query": query})
        return "Hi! I'm a compliance assistant."


class _EmptyRetriever:
    """Always returns zero hits, forcing the verifier to deny grounding."""

    def search(self, query, top_k=3, **_bias):
        return []


class _FixedVectorEmbedder:
    """Returns the same vector for every query, no matter the text — used
    only to deterministically drive a synthetic Retriever's scoring, never
    to assert anything about real semantic relevance."""

    def __init__(self, vector):
        self.vector = vector

    def embed_query(self, text):
        return self.vector


@pytest.fixture(scope="module")
def grounded_retriever():
    """A tiny synthetic 2-section corpus whose single chunk always scores
    well above MIN_SCORE, so every non-empty query deterministically takes
    the grounded/summarize branch — for testing that branch's plumbing
    without a real (billed) embedding call or depending on real relevance."""
    chunks = [
        Chunk(chunk_id="31 CFR 1020.320#0", source_id="31 CFR 1020.320",
              title="Reports by banks of suspicious transactions.",
              text="A suspicious transaction shall be reported by completing a SAR."),
        Chunk(chunk_id="31 CFR 1010.311#0", source_id="31 CFR 1010.311",
              title="Filing obligations.",
              text="A currency transaction report shall be filed for transactions over $10,000."),
    ]
    import numpy as np

    matrix = np.array([[1.0, 0.0], [0.9, 0.1]], dtype=np.float32)
    matrix = matrix / np.linalg.norm(matrix, axis=1, keepdims=True)
    return Retriever(chunks, matrix, _FixedVectorEmbedder([1.0, 0.0]))


# --- Grounded (summarize) branch --------------------------------------------


def test_grounded_query_calls_llm_and_includes_citations(grounded_retriever):
    fake_llm = _FakeSummarizer(reply="Yes, a SAR is required here.")
    agent = ComplianceAgentGraph(llm=fake_llm, retriever=grounded_retriever)

    result = agent.handle("do we need to file a SAR for a structured cash deposit pattern")

    assert result.intent["intent"] == "sar_filing"
    assert result.verification["grounded"] is True
    assert len(fake_llm.calls) == 1  # LLM was actually invoked
    assert "Yes, a SAR is required here." in result.answer
    assert "Citations:" in result.answer
    assert any(c in result.answer for c in result.verification["citations"])
    assert any("[Orchestrator]" in line for line in result.trace)
    assert any("[Planner]" in line for line in result.trace)
    assert any("[Retriever]" in line for line in result.trace)
    assert any("[ComplianceVerifier]" in line for line in result.trace)
    assert any("generated via Bedrock" in line or "Summarizer" in line for line in result.trace)


def test_summarizer_receives_only_cited_evidence(grounded_retriever):
    fake_llm = _FakeSummarizer()
    agent = ComplianceAgentGraph(llm=fake_llm, retriever=grounded_retriever)
    result = agent.handle("what is the CTR threshold for a cash deposit")

    passed_ids = {e["source_id"] for e in fake_llm.calls[0]["evidence"]}
    assert passed_ids == set(result.verification["citations"])


# --- Not-grounded (escalate) branch: LLM-powered, never given evidence ----


def test_ungrounded_query_calls_respond_ungrounded_not_summarize():
    fake_llm = _FakeSummarizer()
    agent = ComplianceAgentGraph(llm=fake_llm, retriever=_EmptyRetriever())

    result = agent.handle("do we need to file a SAR for this wire transfer")

    assert result.verification["grounded"] is False
    # escalate_node calls respond_ungrounded(), never summarize() — the
    # whole point is it's structurally impossible to hallucinate a
    # citation here, because it's never handed any evidence to cite.
    assert fake_llm.calls == [{"query": "do we need to file a SAR for this wire transfer"}]
    assert result.answer == "Hi! I'm a compliance assistant."
    assert "Citations:" not in result.answer
    assert any("generated ungrounded reply" in line for line in result.trace)


def test_ungrounded_query_falls_back_to_static_warning_when_llm_unavailable():
    class _FailingEscalateSummarizer:
        model_id = "fake-failing-model"

        def respond_ungrounded(self, query):
            from bedrock_llm import BedrockUnavailable

            raise BedrockUnavailable("simulated outage")

    agent = ComplianceAgentGraph(llm=_FailingEscalateSummarizer(), retriever=_EmptyRetriever())
    result = agent.handle("do we need to file a SAR for this wire transfer")

    assert result.verification["grounded"] is False
    assert "⚠️" in result.answer
    assert "human compliance officer" in result.answer
    assert "Citations:" not in result.answer
    assert any("LLM unavailable" in line for line in result.trace)


def test_greeting_still_goes_through_the_normal_pipeline_and_gets_a_conversational_reply():
    # A greeting isn't special-cased anywhere in the graph any more (see
    # edit-compliance-graph for why the earlier classifier-based chitchat
    # detector was replaced) — it just happens to not ground, same as any
    # other query that doesn't clear MIN_SCORE, and gets a conversational
    # reply via the exact same escalate_node/respond_ungrounded path.
    fake_llm = _FakeSummarizer()
    agent = ComplianceAgentGraph(llm=fake_llm, retriever=_EmptyRetriever())

    result = agent.handle("Hi")

    assert result.verification["grounded"] is False
    assert result.answer == "Hi! I'm a compliance assistant."
    assert any("[Planner]" in line for line in result.trace)  # not bypassed
    assert any("[Retriever]" in line for line in result.trace)


def test_bedrock_failure_falls_back_to_template_not_crash(grounded_retriever):
    class _FailingSummarizer:
        model_id = "fake-failing-model"

        def summarize(self, **kwargs):
            from bedrock_llm import BedrockUnavailable

            raise BedrockUnavailable("simulated outage")

    agent = ComplianceAgentGraph(llm=_FailingSummarizer(), retriever=grounded_retriever)
    result = agent.handle("do we need to file a SAR for a structured cash deposit pattern")

    # Still grounded (retrieval succeeded) but LLM failed -> template fallback,
    # not a crash and not a silent empty answer.
    assert result.verification["grounded"] is True
    assert "Relevant regulatory text" in result.answer
    assert "Citations:" in result.answer
    assert any("LLM unavailable" in line for line in result.trace)


# --- Edge-case queries through the whole pipeline ---------------------------


@pytest.mark.parametrize(
    "query",
    [
        "",
        "   ",
        "???",
        "a" * 2000,
        "¿Necesitamos presentar un SAR?",
        "what's the best pizza topping in Chicago",  # off-topic
    ],
)
def test_edge_case_queries_do_not_crash(grounded_retriever, query):
    fake_llm = _FakeSummarizer()
    agent = ComplianceAgentGraph(llm=fake_llm, retriever=grounded_retriever)
    result = agent.handle(query)
    assert isinstance(result.answer, str) and result.answer != ""
    assert isinstance(result.trace, list) and len(result.trace) >= 1


# --- _default_llm: LLM_PROVIDER selection (model-agnostic summarizer) ------
# Constructing BedrockSummarizer()/GroqSummarizer() makes no network call
# (both lazy-load their client on first real use), so these are free and
# safe to run without credentials.


def test_default_llm_is_bedrock_when_unset(monkeypatch):
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    assert isinstance(_default_llm(), BedrockSummarizer)


def test_default_llm_is_bedrock_explicitly(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "bedrock")
    assert isinstance(_default_llm(), BedrockSummarizer)


def test_default_llm_is_groq_when_selected(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "groq")
    assert isinstance(_default_llm(), GroqSummarizer)


def test_default_llm_provider_selection_is_case_insensitive(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "GROQ")
    assert isinstance(_default_llm(), GroqSummarizer)


def test_default_llm_rejects_unknown_provider(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "something-else")
    with pytest.raises(ValueError, match="something-else"):
        _default_llm()


def test_default_llm_selects_openai(monkeypatch):
    from openai_llm import OpenAISummarizer

    monkeypatch.setenv("LLM_PROVIDER", "OpenAI")
    assert isinstance(_default_llm(), OpenAISummarizer)


def test_default_llm_selects_anthropic(monkeypatch):
    from anthropic_llm import AnthropicSummarizer

    monkeypatch.setenv("LLM_PROVIDER", "Anthropic")
    assert isinstance(_default_llm(), AnthropicSummarizer)


def test_default_llm_is_read_fresh_not_cached_at_import(monkeypatch):
    # Regression guard: an earlier version of this selection logic read
    # LLM_PROVIDER into a module-level constant at import time, so
    # switching it mid-process (e.g. between two ComplianceAgentGraph()
    # instances, or across tests) silently had no effect.
    monkeypatch.setenv("LLM_PROVIDER", "bedrock")
    assert isinstance(_default_llm(), BedrockSummarizer)
    monkeypatch.setenv("LLM_PROVIDER", "groq")
    assert isinstance(_default_llm(), GroqSummarizer)


def test_compliance_agent_graph_uses_default_llm_when_none_passed(monkeypatch, grounded_retriever):
    monkeypatch.setenv("LLM_PROVIDER", "groq")
    agent = ComplianceAgentGraph(retriever=grounded_retriever)
    assert isinstance(agent.llm, GroqSummarizer)


def test_compliance_agent_graph_explicit_llm_overrides_provider_env(monkeypatch, grounded_retriever):
    # An explicit llm= always wins, regardless of LLM_PROVIDER.
    monkeypatch.setenv("LLM_PROVIDER", "groq")
    fake_llm = _FakeSummarizer()
    agent = ComplianceAgentGraph(llm=fake_llm, retriever=grounded_retriever)
    assert agent.llm is fake_llm


# --- Langfuse tracing wiring (opt-in, additive) -----------------------------
# Core get_langfuse_handler() behavior is covered by test_agent_common.py;
# these confirm ComplianceAgentGraph actually uses it.


def test_no_langfuse_handler_when_unconfigured(monkeypatch, grounded_retriever):
    monkeypatch.delenv("LANGFUSE_PUBLIC_KEY", raising=False)
    monkeypatch.delenv("LANGFUSE_SECRET_KEY", raising=False)
    agent = ComplianceAgentGraph(llm=_FakeSummarizer(), retriever=grounded_retriever)
    assert agent.langfuse_handler is None

    captured = {}
    agent.app.invoke = lambda state, config=None: captured.setdefault("config", config) or {
        "answer": "x", "trace": []
    }
    agent.handle("do we need to file a SAR")
    assert captured["config"] is None


def test_handle_passes_langfuse_callback_when_configured(monkeypatch, grounded_retriever, fake_langfuse):
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk-test")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk-test")

    agent = ComplianceAgentGraph(llm=_FakeSummarizer(), retriever=grounded_retriever)
    assert isinstance(agent.langfuse_handler, fake_langfuse.handler_cls)

    captured = {}

    def _fake_invoke(state, config=None):
        captured["config"] = config
        return {"answer": "the final answer", "trace": []}

    agent.app.invoke = _fake_invoke
    agent.handle("do we need to file a SAR")
    assert captured["config"] == {"callbacks": [agent.langfuse_handler]}
    # traced_invocation() sets the trace's name/tags via propagate_attributes()
    # and its clean input/output via a manual root span (not raw config
    # metadata) — see agent_common.traced_invocation()'s docstring for why.
    assert fake_langfuse.calls == [
        {"type": "propagate_attributes", "trace_name": "ComplianceAgentGraph", "tags": ["compliance"]},
        {
            "type": "span_open",
            "as_type": "span",
            "name": "ComplianceAgentGraph",
            "input": {"query": "do we need to file a SAR"},
            "model": None,
        },
        {"type": "span_update", "output": {"answer": "the final answer"}, "usage_details": None},
    ]


def test_summarizer_node_passes_computed_amount_fact_to_llm():
    """The hint rides in intent_description (interface unchanged) so Nova can't misread $10,500."""
    from agents import summarizer_node

    llm = _FakeSummarizer()
    state = {
        "query": "A customer made a $10,500 cash deposit - do we need a CTR?",
        "intent": {"intent": "ctr_filing", "description": "CTR filing"},
        "evidence": [{"source_id": "31 CFR 1010.311", "title": "t", "text": "x", "score": 0.9}],
        "verification": {"citations": ["31 CFR 1010.311"]},
        "trace": [],
    }
    out = summarizer_node(state, llm=llm)
    desc = llm.calls[0]["intent_description"]
    assert desc.startswith("CTR filing") and "$10,500 is greater than $10,000" in desc
    assert "Citations:" in out["answer"]


def test_summarizer_node_without_hints_leaves_description_unchanged():
    from agents import summarizer_node

    llm = _FakeSummarizer()
    state = {
        "query": "hello there",
        "intent": {"intent": "ctr_filing", "description": "CTR filing"},
        "evidence": [{"source_id": "31 CFR 1010.311", "title": "t", "text": "x", "score": 0.9}],
        "verification": {"citations": ["31 CFR 1010.311"]},
        "trace": [],
    }
    summarizer_node(state, llm=llm)
    assert llm.calls[0]["intent_description"] == "CTR filing"


# --- GitHub #35: acknowledgements and out-of-scope notices -------------------


class _ExplodingRetriever:
    def search(self, *a, **k):
        raise AssertionError("retrieval must not run for an acknowledgement")


@pytest.mark.parametrize("msg", ["ok thanks that helps a lot, appreciate it!", "thanks", "Thank you!", "ok", "got it, thanks"])
def test_acknowledgement_gets_static_reply_without_retrieval_or_llm(msg):
    fake_llm = _FakeSummarizer()
    result = ComplianceAgentGraph(llm=fake_llm, retriever=_ExplodingRetriever()).handle(msg)
    assert "welcome" in result.answer.lower()
    assert fake_llm.calls == []


@pytest.mark.parametrize("msg", ["thanks, but what about CTRs?", "ok so what is a SAR", "why?"])
def test_acknowledgement_with_a_real_question_still_runs_the_pipeline(msg):
    fake_llm = _FakeSummarizer()
    result = ComplianceAgentGraph(llm=fake_llm, retriever=_EmptyRetriever()).handle(msg)
    assert "welcome" not in result.answer.lower()
    assert len(fake_llm.calls) == 1


def test_out_of_scope_framework_gets_a_deterministic_notice_on_grounded_answer(grounded_retriever):
    fake_llm = _FakeSummarizer(reply="Some answer.")
    q = "What are the GDPR data breach notification requirements? Also give me a lasagna recipe. Is a SAR needed?"
    result = ComplianceAgentGraph(llm=fake_llm, retriever=grounded_retriever).handle(q)
    assert result.answer.startswith("Note: not covered")
    assert "GDPR" in result.answer.split("\n")[0] and "non-compliance" in result.answer.split("\n")[0]
    assert "GDPR is NOT covered" in fake_llm.calls[0]["intent_description"]


def test_out_of_scope_notice_also_on_ungrounded_reply():
    result = ComplianceAgentGraph(llm=_FakeSummarizer(), retriever=_EmptyRetriever()).handle("Explain GDPR breach rules")
    assert result.answer.startswith("Note: not covered") and "GDPR" in result.answer


def test_no_notice_for_in_scope_query(grounded_retriever):
    result = ComplianceAgentGraph(llm=_FakeSummarizer(), retriever=grounded_retriever).handle("do we need to file a SAR")
    assert not result.answer.startswith("Note:")
