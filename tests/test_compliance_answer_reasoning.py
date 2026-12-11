"""The compliance ANSWER call's reasoning level (docs/REASONING_LEVELS_REPORT.md, section 10).

Haiku 5.5 with no thinking parameter ran adaptive thinking at medium inside max_tokens=1200 and truncated
(stop_reason max_tokens -> template fallback) on 3 of 12 live queries. The summarize node now gets a private
AnthropicSummarizer copy with thinking off, for claude-haiku-5-5 only. No network, no cost.
"""
import numpy as np
import pytest

from agents import ComplianceAgentGraph, answer_reasoning_effort, _answer_llm
from anthropic_llm import AnthropicSummarizer
from llm_prompts import SYSTEM_PROMPT
from retriever import Chunk, Retriever


class _Block:
    def __init__(self, type_, text=""):
        self.type, self.text = type_, text


class _Usage:
    input_tokens, output_tokens = 10, 5


class _Resp:
    def __init__(self, text, stop_reason):
        self.content = [_Block("text", text)] if text else []
        self.stop_reason, self.usage = stop_reason, _Usage()


def _is_answer_call(kwargs):
    system = kwargs["system"]
    text = system if isinstance(system, str) else "".join(b["text"] for b in system)
    return text == SYSTEM_PROMPT


class _Messages:
    def __init__(self, stop_reason="end_turn"):
        self.stop_reason, self.calls = stop_reason, []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        if _is_answer_call(kwargs):
            return _Resp("A real model answer citing 31 CFR 1010.311.", self.stop_reason)
        return _Resp("NO", "end_turn")


class _Client:
    def __init__(self, stop_reason="end_turn"):
        self.messages = _Messages(stop_reason)


class _Embedder:
    def embed_query(self, text):
        return [1.0, 0.0]


@pytest.fixture
def retriever():
    chunks = [Chunk(chunk_id="31 CFR 1010.311#0", source_id="31 CFR 1010.311", title="Filing obligations.",
                    text="A currency transaction report shall be filed for transactions over $10,000.")]
    return Retriever(chunks, np.array([[1.0, 0.0]], dtype=np.float32), _Embedder())


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for var in ("COMPLIANCE_ANSWER_REASONING_EFFORT", "ANTHROPIC_REASONING_EFFORT", "STRUCTURING_INTENT"):
        monkeypatch.delenv(var, raising=False)


def _anthropic(model_id, client):
    llm = AnthropicSummarizer(model_id=model_id, api_key="fake-key-not-used")
    llm._client = client
    return llm


def _patch_anthropic_sdk(monkeypatch, client):
    """The private copy builds its own client lazily; hand it the same fake."""
    import anthropic

    monkeypatch.setattr(anthropic, "Anthropic", lambda api_key=None, **_kw: client)


def test_effort_defaults_off_for_haiku_only():
    assert answer_reasoning_effort("claude-haiku-5-5") == "off"
    assert answer_reasoning_effort("claude-sonnet-5-5") is None
    assert answer_reasoning_effort(None) is None


@pytest.mark.parametrize("env,expected", [("low", "low"), ("MEDIUM", "medium"), ("high", "high"), ("off", "off"),
                                          ("default", None), ("bogus", None)])
def test_effort_env_override(monkeypatch, env, expected):
    monkeypatch.setenv("COMPLIANCE_ANSWER_REASONING_EFFORT", env)
    assert answer_reasoning_effort("claude-haiku-5-5") == expected
    if expected:  # an explicit level also applies to any model
        assert answer_reasoning_effort("claude-sonnet-5-5") == expected


def test_answer_llm_is_a_private_copy_sharing_usage_totals():
    base = _anthropic("claude-haiku-5-5", _Client())
    answer = _answer_llm(base)
    assert answer is not base and answer.reasoning_effort == "off"
    assert base.reasoning_effort is None  # the shared object is never mutated
    assert answer.usage_totals is base.usage_totals  # cost accounting stays whole


def test_answer_llm_unchanged_for_other_models_and_providers():
    sonnet = _anthropic("claude-sonnet-5-5", _Client())
    assert _answer_llm(sonnet) is sonnet

    class Other:
        model_id = "claude-haiku-5-5"

    other = Other()
    assert _answer_llm(other) is other


def test_default_default_keeps_old_request(monkeypatch):
    monkeypatch.setenv("COMPLIANCE_ANSWER_REASONING_EFFORT", "default")
    haiku = _anthropic("claude-haiku-5-5", _Client())
    assert _answer_llm(haiku) is haiku


def test_graph_answer_call_sends_thinking_disabled_other_calls_unchanged(monkeypatch, retriever):
    client = _Client()
    _patch_anthropic_sdk(monkeypatch, client)
    llm = _anthropic("claude-haiku-5-5", client)
    agent = ComplianceAgentGraph(llm=llm, retriever=retriever)
    assert agent.llm is llm and agent.answer_llm is not llm
    result = agent.handle("what is the CTR threshold for a cash deposit")
    assert "real model answer" in result.answer
    answer_calls = [c for c in client.messages.calls if _is_answer_call(c)]
    assert answer_calls and all(c["thinking"] == {"type": "disabled"} and c["max_tokens"] == 1200 for c in answer_calls)
    # a call made through the shared llm itself still sends no thinking parameter
    client.messages.calls.clear()
    llm.chat("sys", "user")
    assert "thinking" not in client.messages.calls[0]


def test_truncation_still_falls_back_to_template(monkeypatch, retriever):
    client = _Client(stop_reason="max_tokens")
    _patch_anthropic_sdk(monkeypatch, client)
    agent = ComplianceAgentGraph(llm=_anthropic("claude-haiku-5-5", client), retriever=retriever)
    result = agent.handle("what is the CTR threshold for a cash deposit")
    assert any("template fallback" in line for line in result.trace)
    assert "real model answer" not in result.answer and "31 CFR 1010.311" in result.answer
