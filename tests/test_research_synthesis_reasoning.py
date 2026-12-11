"""Research SYNTHESIS call's reasoning level (RESEARCH_REASONING_EFFORT).

Haiku 5.5 with no thinking parameter ran adaptive thinking inside max_tokens=1200 and truncated the long
synthesis (stop_reason max_tokens -> raw template fallback) in the Orchestrator end-to-end check. The
synthesize node now gets a private medium-effort AnthropicSummarizer copy, for claude-haiku-5-5 only.
Same pattern as tests/test_compliance_answer_reasoning.py. No network, no cost.
"""
import pytest

from anthropic_llm import AnthropicSummarizer
from research_agent import ResearchAgentGraph, _synthesis_llm, synthesis_reasoning_effort
from research_prompts import RESEARCH_SYNTHESIS_SYSTEM_PROMPT, TOPIC_EXTRACTION_SYSTEM_PROMPT


class _Block:
    def __init__(self, text):
        self.type, self.text = "text", text


class _Usage:
    input_tokens, output_tokens = 10, 5


class _Resp:
    def __init__(self, text, stop_reason):
        self.content, self.stop_reason, self.usage = [_Block(text)], stop_reason, _Usage()


def _system_text(kwargs):
    system = kwargs["system"]
    return system if isinstance(system, str) else "".join(b["text"] for b in system)


class _Messages:
    def __init__(self, stop_reason="end_turn"):
        self.stop_reason, self.calls = stop_reason, []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        if _system_text(kwargs) == RESEARCH_SYNTHESIS_SYSTEM_PROMPT:
            return _Resp("A synthesized sourced report.", self.stop_reason)
        return _Resp('["fincen guidance"]', "end_turn")


class _Client:
    def __init__(self, stop_reason="end_turn"):
        self.messages = _Messages(stop_reason)


class _Searcher:
    def search(self, topic, *a, **k):
        return [{"title": "T", "url": "http://x", "snippet": "S", "body": "S"}]


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for var in ("RESEARCH_REASONING_EFFORT", "ANTHROPIC_REASONING_EFFORT"):
        monkeypatch.delenv(var, raising=False)


def _anthropic(model_id, client):
    llm = AnthropicSummarizer(model_id=model_id, api_key="fake-key-not-used")
    llm._client = client
    return llm


def _patch_sdk(monkeypatch, client):
    import anthropic

    monkeypatch.setattr(anthropic, "Anthropic", lambda api_key=None, **_kw: client)


def test_effort_defaults_medium_for_haiku_only():
    assert synthesis_reasoning_effort("claude-haiku-5-5") == "medium"
    assert synthesis_reasoning_effort("claude-sonnet-5-5") is None
    assert synthesis_reasoning_effort(None) is None


@pytest.mark.parametrize("env,expected", [("low", "low"), ("MEDIUM", "medium"), ("high", "high"), ("off", "off"),
                                          ("default", None), ("bogus", None)])
def test_effort_env_override(monkeypatch, env, expected):
    monkeypatch.setenv("RESEARCH_REASONING_EFFORT", env)
    assert synthesis_reasoning_effort("claude-haiku-5-5") == expected
    if expected:
        assert synthesis_reasoning_effort("claude-sonnet-5-5") == expected


def test_synthesis_llm_is_a_private_copy_sharing_usage_totals():
    base = _anthropic("claude-haiku-5-5", _Client())
    copy = _synthesis_llm(base)
    assert copy is not base and copy.reasoning_effort == "medium"
    assert base.reasoning_effort is None
    assert copy.usage_totals is base.usage_totals


def test_synthesis_llm_unchanged_for_other_models_and_providers():
    sonnet = _anthropic("claude-sonnet-5-5", _Client())
    assert _synthesis_llm(sonnet) is sonnet

    class Other:
        model_id = "claude-haiku-5-5"

    other = Other()
    assert _synthesis_llm(other) is other


def test_default_keyword_restores_old_request(monkeypatch):
    monkeypatch.setenv("RESEARCH_REASONING_EFFORT", "default")
    haiku = _anthropic("claude-haiku-5-5", _Client())
    assert _synthesis_llm(haiku) is haiku


def test_graph_synthesis_sends_medium_effort_with_enlarged_budget_topic_extraction_unchanged(monkeypatch):
    client = _Client()
    _patch_sdk(monkeypatch, client)
    llm = _anthropic("claude-haiku-5-5", client)
    agent = ResearchAgentGraph(llm=llm, web_searcher=_Searcher())
    assert agent.llm is llm and agent.synthesis_llm is not llm
    result = agent.handle("research recent FinCEN guidance on beneficial ownership reporting")
    assert "synthesized sourced report" in result.answer
    synth = [c for c in client.messages.calls if _system_text(c) == RESEARCH_SYNTHESIS_SYSTEM_PROMPT]
    assert synth and all(c["output_config"] == {"effort": "medium"} and "thinking" not in c for c in synth)
    # medium thinking counts against max_tokens, so the budget must be the enlarged one, not 1200
    from anthropic_llm import MAX_TOKENS, REASONING_MAX_TOKENS

    assert REASONING_MAX_TOKENS >= 3 * MAX_TOKENS
    assert all(c["max_tokens"] == REASONING_MAX_TOKENS for c in synth)
    others = [c for c in client.messages.calls if _system_text(c) != RESEARCH_SYNTHESIS_SYSTEM_PROMPT]
    assert all("thinking" not in c and "output_config" not in c and c["max_tokens"] == 1200 for c in others)


def test_truncation_still_falls_back_to_template(monkeypatch):
    client = _Client(stop_reason="max_tokens")
    _patch_sdk(monkeypatch, client)
    agent = ResearchAgentGraph(llm=_anthropic("claude-haiku-5-5", client), web_searcher=_Searcher())
    result = agent.handle("research recent FinCEN guidance on beneficial ownership reporting")
    assert "synthesized sourced report" not in result.answer
    assert any("template fallback" in line for line in result.trace)
