"""Tests for AnthropicSummarizer — mocked, no real Anthropic API calls (no cost).

Mirrors test_openai_llm.py: the lazy `client` property is bypassed by
setting `_client` to a fake object. Live checks are gated behind
RUN_LIVE_ANTHROPIC_TESTS (see the bottom of this file).
"""
import os

import pytest

from anthropic_llm import DEFAULT_MODEL_ID, AnthropicSummarizer, AnthropicUnavailable


class _Block:
    def __init__(self, type_, text=""):
        self.type = type_
        self.text = text


class _FakeUsage:
    def __init__(self, input_tokens=10, output_tokens=5):
        self.input_tokens = input_tokens
        self.output_tokens = output_tokens


class _FakeResponse:
    def __init__(self, content_blocks, stop_reason="end_turn"):
        self.content = content_blocks
        self.stop_reason = stop_reason
        self.usage = _FakeUsage()


class _FakeMessages:
    def __init__(self, reply, stop_reason="end_turn"):
        self.reply = reply
        self.stop_reason = stop_reason
        self.received_kwargs = None

    def create(self, **kwargs):
        self.received_kwargs = kwargs
        blocks = [_Block("text", self.reply)] if self.reply is not None else []
        return _FakeResponse(blocks, self.stop_reason)


class _FakeClient:
    def __init__(self, reply="A fake answer citing 31 CFR 1020.320.", stop_reason="end_turn"):
        self.messages = _FakeMessages(reply, stop_reason)


class _FailingMessages:
    def create(self, **kwargs):
        raise RuntimeError("simulated Anthropic rate limit / auth error")


class _FailingClient:
    def __init__(self):
        self.messages = _FailingMessages()


def _system_text(kwargs):
    """The system prompt text, whether sent as a plain string (caching off)
    or as cached content blocks (the default)."""
    system = kwargs["system"]
    return system if isinstance(system, str) else "".join(b["text"] for b in system)


def _summarizer(fake_client, **kwargs):
    s = AnthropicSummarizer(api_key="fake-key-not-used", **kwargs)
    s._client = fake_client
    return s


EVIDENCE = [
    {
        "source_id": "31 CFR 1020.320",
        "title": "Reports by banks of suspicious transactions.",
        "text": "A suspicious transaction shall be reported by completing a SAR.",
    }
]


def _summarize(s):
    return s.summarize(query="do we need to file a SAR?", intent_description="SAR filing", evidence=EVIDENCE)


def _call(s, which):
    if which == "summarize":
        return _summarize(s)
    if which == "respond_ungrounded":
        return s.respond_ungrounded("hi")
    return s.chat("a", "b")


def test_default_model_is_haiku_5_5():
    assert DEFAULT_MODEL_ID == "claude-haiku-5-5"
    assert AnthropicSummarizer(api_key="x").model_id == "claude-haiku-5-5"


def test_summarize_returns_stripped_content_and_sends_prompts():
    fake = _FakeClient(reply="  Yes, file a SAR.  \n")
    assert _summarize(_summarizer(fake)) == "Yes, file a SAR."
    kwargs = fake.messages.received_kwargs
    # Anthropic takes the system prompt as a top-level field, not a message.
    assert "regulatory compliance assistant" in _system_text(kwargs)
    assert kwargs["messages"] == [{"role": "user", "content": kwargs["messages"][0]["content"]}]
    assert "31 CFR 1020.320" in kwargs["messages"][0]["content"]


@pytest.mark.parametrize("model", ["claude-sonnet-5-5", "claude-opus-5-5", "claude-haiku-5-5"])
def test_request_has_token_cap_and_never_a_temperature(model):
    # claude-sonnet-5-5/claude-opus-5-5 reject `temperature` with HTTP 400
    # (verified live) and the SDK has no such parameter, so it is never sent.
    fake = _FakeClient()
    _summarizer(fake, model_id=model, temperature=0.9).chat("sys", "user")
    kwargs = fake.messages.received_kwargs
    assert kwargs["model"] == model
    assert kwargs["max_tokens"] == 1200
    assert "temperature" not in kwargs


def test_respond_ungrounded_uses_ungrounded_prompt_and_no_evidence():
    from llm_prompts import UNGROUNDED_SYSTEM_PROMPT

    fake = _FakeClient(reply="Hello!")
    assert _summarizer(fake).respond_ungrounded("hi") == "Hello!"
    kwargs = fake.messages.received_kwargs
    assert _system_text(kwargs) == UNGROUNDED_SYSTEM_PROMPT
    assert "31 CFR" not in kwargs["messages"][0]["content"]


def test_chat_passes_callers_own_prompts():
    fake = _FakeClient(reply="ok")
    assert _summarizer(fake).chat("my system", "my user") == "ok"
    kwargs = fake.messages.received_kwargs
    assert _system_text(kwargs) == "my system"
    assert kwargs["messages"][0]["content"] == "my user"


def test_text_blocks_are_joined_and_non_text_blocks_ignored():
    class _Multi:
        def create(self, **kwargs):
            return _FakeResponse([_Block("thinking", "private"), _Block("text", "Hello "), _Block("text", "world")])

    client = type("_C", (), {"messages": _Multi()})()
    assert _summarizer(client).chat("a", "b") == "Hello world"


def test_usage_totals_accumulate_across_calls():
    s = _summarizer(_FakeClient())
    s.chat("a", "b")
    s.chat("a", "b")
    assert s.usage_totals["prompt_tokens"] == 20
    assert s.usage_totals["completion_tokens"] == 10
    assert s.usage_totals["calls"] == 2
    # a response with no cache fields adds nothing to the cache counters
    assert s.usage_totals["cache_read_tokens"] == 0
    assert s.usage_totals["cache_write_1h_tokens"] == 0 and s.usage_totals["cache_write_5m_tokens"] == 0


# --- reasoning control (ANTHROPIC_REASONING_EFFORT / reasoning_effort) ---


def _kwargs_for(monkeypatch, env=None, **ctor):
    monkeypatch.delenv("ANTHROPIC_REASONING_EFFORT", raising=False)
    if env is not None:
        monkeypatch.setenv("ANTHROPIC_REASONING_EFFORT", env)
    fake = _FakeClient()
    _summarizer(fake, model_id="claude-haiku-5-5", **ctor).chat("sys", "user")
    return fake.messages.received_kwargs


@pytest.mark.parametrize("env", [None, "", "default", "bogus"])
def test_reasoning_default_sends_no_thinking_or_effort(monkeypatch, env):
    kwargs = _kwargs_for(monkeypatch, env)
    assert "thinking" not in kwargs and "output_config" not in kwargs
    assert kwargs["max_tokens"] == 1200


def test_reasoning_off_disables_thinking_only(monkeypatch):
    kwargs = _kwargs_for(monkeypatch, "off")
    assert kwargs["thinking"] == {"type": "disabled"}
    assert "output_config" not in kwargs and "temperature" not in kwargs
    assert kwargs["max_tokens"] == 1200


@pytest.mark.parametrize("level", ["low", "medium", "high"])
def test_reasoning_level_sets_effort_and_raises_max_tokens(monkeypatch, level):
    kwargs = _kwargs_for(monkeypatch, level.upper())
    assert kwargs["output_config"] == {"effort": level}
    assert "thinking" not in kwargs  # adaptive is the model default; never budget_tokens
    assert kwargs["max_tokens"] == 4096 and kwargs["max_tokens"] > 1200
    assert "temperature" not in kwargs


def test_reasoning_constructor_arg_beats_env(monkeypatch):
    kwargs = _kwargs_for(monkeypatch, "low", reasoning_effort="off")
    assert kwargs["thinking"] == {"type": "disabled"}


def test_thinking_blocks_are_skipped_counted_and_tokens_include_reasoning(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_REASONING_EFFORT", "low")

    class _Msgs:
        def create(self, **kwargs):
            r = _FakeResponse([_Block("thinking", "secret chain"), _Block("text", "VALID")])
            r.usage = _FakeUsage(input_tokens=100, output_tokens=350)  # output includes thinking tokens
            return r

    class _Client:
        messages = _Msgs()

    s = _summarizer(_Client(), model_id="claude-haiku-5-5")
    assert s.chat("sys", "user") == "VALID"
    assert s.usage_totals["thinking_blocks"] == 1
    assert s.usage_totals["completion_tokens"] == 350


def test_reasoning_only_response_raises_unavailable(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_REASONING_EFFORT", "medium")

    class _Msgs:
        def create(self, **kwargs):
            return _FakeResponse([_Block("thinking", "")], stop_reason="max_tokens")

    class _Client:
        messages = _Msgs()

    with pytest.raises(AnthropicUnavailable):
        _summarizer(_Client(), model_id="claude-haiku-5-5").chat("sys", "user")


def test_reasoning_request_failure_degrades_to_unavailable(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_REASONING_EFFORT", "low")
    with pytest.raises(AnthropicUnavailable):
        _summarizer(_FailingClient(), model_id="claude-haiku-5-5").chat("sys", "user")


@pytest.mark.parametrize("call", ["summarize", "respond_ungrounded", "chat"])
def test_sdk_failure_raises_anthropic_unavailable(call):
    with pytest.raises(AnthropicUnavailable):
        _call(_summarizer(_FailingClient()), call)


@pytest.mark.parametrize("call", ["summarize", "respond_ungrounded", "chat"])
def test_empty_content_raises_anthropic_unavailable(call):
    with pytest.raises(AnthropicUnavailable, match="empty"):
        _call(_summarizer(_FakeClient(reply="  ")), call)


@pytest.mark.parametrize("call", ["summarize", "respond_ungrounded", "chat"])
def test_no_text_block_raises_anthropic_unavailable(call):
    with pytest.raises(AnthropicUnavailable, match="empty"):
        _call(_summarizer(_FakeClient(reply=None)), call)


@pytest.mark.parametrize("call", ["summarize", "respond_ungrounded", "chat"])
def test_truncated_answer_raises_anthropic_unavailable(call):
    s = _summarizer(_FakeClient(reply="Kubernetes is a", stop_reason="max_tokens"))
    with pytest.raises(AnthropicUnavailable, match="max_tokens"):
        _call(s, call)


def test_missing_api_key_raises_anthropic_unavailable(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    s = AnthropicSummarizer(api_key=None)
    with pytest.raises(AnthropicUnavailable, match="ANTHROPIC_API_KEY"):
        s.chat("a", "b")


def test_chat_records_generation_with_model_and_usage(monkeypatch, fake_langfuse):
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk-test")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk-test")
    _summarizer(_FakeClient(reply="hi")).chat("a", "b")
    span_open = [c for c in fake_langfuse.calls if c["type"] == "span_open"][0]
    span_update = [c for c in fake_langfuse.calls if c["type"] == "span_update"][0]
    assert span_open["as_type"] == "generation"
    assert span_open["name"] == "anthropic-chat"
    assert span_open["model"] == "claude-haiku-5-5"
    assert span_update["usage_details"] == {"input": 10, "output": 5, "total": 15}


def test_planner_degrades_to_fallback_when_anthropic_is_down():
    # Boundary contract: an agent catching its LLM failure must treat
    # AnthropicUnavailable like the other providers' (never raise).
    from planner_agent import PlannerGraph

    result = PlannerGraph(llm=_summarizer(_FailingClient())).handle("what does 31 CFR 1010.311 say about CTRs?")
    assert result.subtasks and all("agent" in t for t in result.subtasks)


# ---- prompt caching (1h default) ------------------------------------------

class _CacheUsage:
    """A usage object carrying cache fields, like the real API's."""

    def __init__(self, input_tokens=10, output_tokens=5, read=0, write_1h=0, write_5m=0, breakdown=True):
        self.input_tokens = input_tokens
        self.output_tokens = output_tokens
        self.cache_read_input_tokens = read
        self.cache_creation_input_tokens = write_1h + write_5m
        if breakdown:
            self.cache_creation = type(
                "_CC", (), {"ephemeral_1h_input_tokens": write_1h, "ephemeral_5m_input_tokens": write_5m}
            )()


def test_system_prompt_is_one_cached_block_with_1h_ttl_by_default(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_CACHE_TTL", raising=False)
    fake = _FakeClient()
    _summarizer(fake).chat("my system", "my user")
    system = fake.messages.received_kwargs["system"]
    assert system == [
        {"type": "text", "text": "my system", "cache_control": {"type": "ephemeral", "ttl": "1h"}}
    ]


@pytest.mark.parametrize("which", ["summarize", "ungrounded", "chat"])
def test_all_three_methods_send_the_cached_system_block(monkeypatch, which):
    monkeypatch.delenv("ANTHROPIC_CACHE_TTL", raising=False)
    fake = _FakeClient()
    _call(_summarizer(fake), which)
    system = fake.messages.received_kwargs["system"]
    assert system[0]["cache_control"] == {"type": "ephemeral", "ttl": "1h"}


@pytest.mark.parametrize("value,expected", [("1h", "1h"), ("5m", "5m"), ("1H", "1h"), ("bogus", "1h"), ("", "1h")])
def test_ttl_env_values(monkeypatch, value, expected):
    monkeypatch.setenv("ANTHROPIC_CACHE_TTL", value)
    fake = _FakeClient()
    _summarizer(fake).chat("a", "b")
    assert fake.messages.received_kwargs["system"][0]["cache_control"]["ttl"] == expected


@pytest.mark.parametrize("value", ["off", "OFF"])
def test_ttl_off_sends_the_plain_pre_caching_request(monkeypatch, value):
    monkeypatch.setenv("ANTHROPIC_CACHE_TTL", value)
    fake = _FakeClient()
    _summarizer(fake).chat("my system", "my user")
    kwargs = fake.messages.received_kwargs
    assert kwargs["system"] == "my system"  # a plain string, no content blocks
    assert "cache_control" not in str(kwargs)


class _Rejecting400Messages:
    """Rejects any request carrying cache_control with a 400, accepts the rest."""

    def __init__(self):
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        if "cache_control" in str(kwargs):

            class _Bad(Exception):
                status_code = 400

            raise _Bad("cache_control: Extra inputs are not permitted")
        return _FakeResponse([_Block("text", "ok")])


def test_400_on_cache_control_retries_once_without_it_and_stays_off(monkeypatch, capsys):
    monkeypatch.delenv("ANTHROPIC_CACHE_TTL", raising=False)
    messages = _Rejecting400Messages()
    client = type("_C", (), {"messages": messages})()
    s = _summarizer(client)
    assert s.chat("sys", "u1") == "ok"
    assert s.cache_rejected is True
    assert len(messages.calls) == 2 and "cache_control" not in str(messages.calls[1])
    assert "rejected cache_control" in capsys.readouterr().err
    # second call goes straight to the plain request: no wasted failing call
    assert s.chat("sys", "u2") == "ok"
    assert len(messages.calls) == 3 and "cache_control" not in str(messages.calls[2])


def test_non_400_errors_are_not_treated_as_a_cache_rejection():
    s = _summarizer(_FailingClient())  # RuntimeError, no status_code
    with pytest.raises(AnthropicUnavailable):
        s.chat("a", "b")
    assert s.cache_rejected is False


def test_400_that_persists_without_cache_control_still_raises_anthropic_unavailable(monkeypatch):
    class _Always400:
        def create(self, **kwargs):
            class _Bad(Exception):
                status_code = 400

            raise _Bad("invalid request")

    s = _summarizer(type("_C", (), {"messages": _Always400()})())
    with pytest.raises(AnthropicUnavailable):
        s.chat("a", "b")


def test_usage_accounting_separates_uncached_write_and_read_tokens(monkeypatch):
    class _Msgs:
        def __init__(self):
            self.usages = iter(
                [
                    _CacheUsage(input_tokens=30, output_tokens=10, write_1h=2000),
                    _CacheUsage(input_tokens=25, output_tokens=8, read=2000),
                    _CacheUsage(input_tokens=20, output_tokens=6, write_5m=500),
                ]
            )

        def create(self, **kwargs):
            r = _FakeResponse([_Block("text", "ok")])
            r.usage = next(self.usages)
            return r

    s = _summarizer(type("_C", (), {"messages": _Msgs()})())
    for _ in range(3):
        s.chat("a", "b")
    assert s.usage_totals == {
        "prompt_tokens": 75,
        "completion_tokens": 24,
        "calls": 3,
        "cache_write_5m_tokens": 500,
        "cache_write_1h_tokens": 2000,
        "cache_read_tokens": 2000,
        "thinking_blocks": 0,
    }


def test_usage_without_a_breakdown_attributes_writes_to_the_configured_ttl(monkeypatch):
    class _Msgs:
        def create(self, **kwargs):
            r = _FakeResponse([_Block("text", "ok")])
            r.usage = _CacheUsage(input_tokens=5, output_tokens=5, write_1h=300, breakdown=False)
            return r

    monkeypatch.setenv("ANTHROPIC_CACHE_TTL", "5m")
    s = _summarizer(type("_C", (), {"messages": _Msgs()})())
    s.chat("a", "b")
    assert s.usage_totals["cache_write_5m_tokens"] == 300 and s.usage_totals["cache_write_1h_tokens"] == 0


def test_generation_usage_details_include_cache_tokens_only_when_present(monkeypatch, fake_langfuse):
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk-test")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk-test")

    class _Msgs:
        def create(self, **kwargs):
            r = _FakeResponse([_Block("text", "hi")])
            r.usage = _CacheUsage(input_tokens=10, output_tokens=5, read=1500, write_1h=0)
            return r

    _summarizer(type("_C", (), {"messages": _Msgs()})()).chat("a", "b")
    update = [c for c in fake_langfuse.calls if c["type"] == "span_update"][0]
    assert update["usage_details"] == {"input": 10, "output": 5, "total": 15, "cache_read_input_tokens": 1500}


def test_cost_usd_applies_the_documented_multipliers():
    from anthropic_llm import cost_usd

    totals = {
        "prompt_tokens": 1_000_000,
        "completion_tokens": 1_000_000,
        "cache_write_5m_tokens": 1_000_000,
        "cache_write_1h_tokens": 1_000_000,
        "cache_read_tokens": 1_000_000,
    }
    # base $2 in / $10 out: 2*(1 + 1.25 + 2 + 0.1) + 10 = 18.7
    assert cost_usd(totals, 2.0, 10.0) == pytest.approx(18.7)
    assert cost_usd({}, 2.0, 10.0) == 0.0
    # a model listed at a 0.05x read price: 2*(1 + 1.25 + 2 + 0.05) + 10 = 18.6
    assert cost_usd(totals, 2.0, 10.0, read_multiplier=0.05) == pytest.approx(18.6)


@pytest.mark.skipif(
    os.environ.get("RUN_LIVE_ANTHROPIC_TESTS") != "1" or not os.environ.get("ANTHROPIC_API_KEY"),
    reason="live Anthropic test disabled by default (real, billed call); set RUN_LIVE_ANTHROPIC_TESTS=1 and ANTHROPIC_API_KEY",
)
@pytest.mark.parametrize("model", ["claude-sonnet-5-5", "claude-opus-5-5"])
def test_live_chat_roundtrip(model):
    s = AnthropicSummarizer(model_id=model)
    assert s.chat("You are terse.", "Reply with exactly: ok").strip()
    assert s.usage_totals["calls"] == 1 and s.usage_totals["prompt_tokens"] > 0


def test_chat_max_tokens_override_applies_to_that_call_only():
    from anthropic_llm import MAX_TOKENS_LONG_CONTEXT

    client = _FakeClient(reply="ok")
    s = _summarizer(client)
    s.chat("a", "b", max_tokens=MAX_TOKENS_LONG_CONTEXT)
    assert client.messages.received_kwargs["max_tokens"] == MAX_TOKENS_LONG_CONTEXT
    s.chat("a", "b")
    assert client.messages.received_kwargs["max_tokens"] == 1200
