"""The multi-part COMPOSE call's reasoning level (fix/anthropic-max-tokens). No network, no cost.

Measured live: with no thinking parameter Haiku 5.5 runs adaptive thinking inside max_tokens=1200, the composed
multi-part answer is ~1000+ tokens of text, so the call hit stop_reason max_tokens and the orchestrator fell back to
concatenated agent answers. The compose step now gets a private thinking-off copy (Haiku 5.5 only), like the
compliance answer call. max_tokens stays 1200; a truncated or empty reply still raises AnthropicUnavailable.
"""
import pytest

from anthropic_llm import AnthropicSummarizer, AnthropicUnavailable
from orchestrator_agent import _compose, _compose_llm, compose_reasoning_effort
from orchestrator_prompts import COMPOSER_SYSTEM_PROMPT


class _Block:
    def __init__(self, type_, text=""):
        self.type, self.text = type_, text


class _Usage:
    input_tokens, output_tokens = 10, 5


class _Resp:
    def __init__(self, blocks, stop_reason):
        self.content, self.stop_reason, self.usage = blocks, stop_reason, _Usage()


class _Messages:
    def __init__(self, blocks, stop_reason):
        self.blocks, self.stop_reason, self.calls = blocks, stop_reason, []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return _Resp(self.blocks, self.stop_reason)


class _Client:
    def __init__(self, blocks=None, stop_reason="end_turn"):
        self.messages = _Messages(blocks if blocks is not None else [_Block("text", "Composed answer.")], stop_reason)


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for var in ("COMPOSE_REASONING_EFFORT", "ANTHROPIC_REASONING_EFFORT", "ANTHROPIC_CACHE_TTL"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("ANTHROPIC_CACHE_TTL", "off")


def _llm(client, model_id="claude-haiku-5-5"):
    llm = AnthropicSummarizer(model_id=model_id, api_key="fake-key-not-used")
    llm._client = client
    return llm


def _patch_sdk(monkeypatch, client):
    import anthropic

    monkeypatch.setattr(anthropic, "Anthropic", lambda api_key=None, **_kw: client)


def _state():
    results = [{"agent": "compliance", "task": "CTR", "answer": "A CTR is over $10,000.", "status": "ok"},
               {"agent": "compliance", "task": "SAR", "answer": "A SAR is $5,000 or more.", "status": "ok"}]
    return {"query": "CTR and SAR?", "subtask_results": results, "trace": []}


def test_effort_defaults_off_for_haiku_only():
    assert compose_reasoning_effort("claude-haiku-5-5") == "off"
    assert compose_reasoning_effort("claude-sonnet-5-5") is None
    assert compose_reasoning_effort(None) is None


@pytest.mark.parametrize("env,expected", [("low", "low"), ("HIGH", "high"), ("off", "off"), ("default", None), ("bogus", None)])
def test_compose_env_override(monkeypatch, env, expected):
    monkeypatch.setenv("COMPOSE_REASONING_EFFORT", env)
    assert compose_reasoning_effort("claude-haiku-5-5") == expected


def test_global_anthropic_effort_env_is_respected(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_REASONING_EFFORT", "high")
    assert compose_reasoning_effort("claude-haiku-5-5") is None  # operator's explicit choice stands
    monkeypatch.setenv("COMPOSE_REASONING_EFFORT", "off")  # the compose-specific variable still wins
    assert compose_reasoning_effort("claude-haiku-5-5") == "off"


def test_compose_llm_is_private_copy_sharing_usage_totals():
    base = _llm(_Client())
    compose = _compose_llm(base)
    assert compose is not base and compose.reasoning_effort == "off"
    assert base.reasoning_effort is None
    assert compose.usage_totals is base.usage_totals


def test_compose_llm_unchanged_for_other_models_and_providers(monkeypatch):
    sonnet = _llm(_Client(), "claude-sonnet-5-5")
    assert _compose_llm(sonnet) is sonnet

    class Other:
        model_id = "claude-haiku-5-5"

    other = Other()
    assert _compose_llm(other) is other
    monkeypatch.setenv("COMPOSE_REASONING_EFFORT", "default")
    haiku = _llm(_Client())
    assert _compose_llm(haiku) is haiku


def test_compose_request_params_off_vs_planner_style_default(monkeypatch):
    client = _Client()
    _patch_sdk(monkeypatch, client)
    shared = _llm(client)
    out = _compose(_state(), llm=_compose_llm(shared))
    assert out["answer"] == "Composed answer."
    call = client.messages.calls[0]
    assert call["thinking"] == {"type": "disabled"} and call["max_tokens"] == 1200
    shared.chat("sys", "user")  # the shared client's own request is unchanged
    assert "thinking" not in client.messages.calls[1] and client.messages.calls[1]["max_tokens"] == 1200


@pytest.mark.parametrize("blocks,stop", [
    ([_Block("thinking")], "max_tokens"),                      # thinking ate the whole budget, no text
    ([_Block("thinking"), _Block("text", "Partial answ")], "max_tokens"),  # truncated text
    ([], "max_tokens"),                                         # empty
])
def test_truncated_compose_never_raises_and_concatenates_agent_answers(monkeypatch, blocks, stop):
    client = _Client(blocks, stop)
    _patch_sdk(monkeypatch, client)
    out = _compose(_state(), llm=_compose_llm(_llm(client)))
    assert "A CTR is over $10,000." in out["answer"] and "A SAR is $5,000 or more." in out["answer"]
    assert "LLM unavailable" in " ".join(out["trace"])


def test_truncated_reply_raises_typed_exception_at_the_client():
    with pytest.raises(AnthropicUnavailable, match="max_tokens"):
        _llm(_Client([_Block("text", "Partial")], "max_tokens")).chat(COMPOSER_SYSTEM_PROMPT, "x")


def test_orchestrator_uses_compose_copy(monkeypatch):
    from orchestrator_agent import OrchestratorGraph

    class _Agent:
        def handle(self, *a, **k):
            raise AssertionError("not called")

    client = _Client()
    _patch_sdk(monkeypatch, client)
    base = _llm(client)
    orch = OrchestratorGraph(llm=base, agents={"compliance": _Agent()})
    assert orch.llm is base and orch.compose_llm is not base and orch.compose_llm.reasoning_effort == "off"
