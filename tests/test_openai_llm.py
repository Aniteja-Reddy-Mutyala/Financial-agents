"""Tests for OpenAISummarizer — mocked, no real OpenAI API calls (no cost).

Mirrors test_groq_llm.py: the lazy `client` property is bypassed by
setting `_client` to a fake object.
"""
import pytest

from openai_llm import DEFAULT_MODEL_ID, OpenAISummarizer, OpenAIUnavailable


class _FakeMessage:
    def __init__(self, content):
        self.content = content


class _FakeChoice:
    def __init__(self, content, finish_reason="stop"):
        self.message = _FakeMessage(content)
        self.finish_reason = finish_reason


class _FakeUsage:
    def __init__(self, prompt_tokens=10, completion_tokens=5, total_tokens=15):
        self.prompt_tokens = prompt_tokens
        self.completion_tokens = completion_tokens
        self.total_tokens = total_tokens


class _FakeResponse:
    def __init__(self, content, finish_reason="stop"):
        self.choices = [_FakeChoice(content, finish_reason)]
        self.usage = _FakeUsage()


class _FakeCompletions:
    def __init__(self, reply, finish_reason="stop"):
        self.reply = reply
        self.finish_reason = finish_reason
        self.received_kwargs = None

    def create(self, **kwargs):
        self.received_kwargs = kwargs
        return _FakeResponse(self.reply, self.finish_reason)


class _FakeClient:
    def __init__(self, reply="A fake answer citing 31 CFR 1020.320.", finish_reason="stop"):
        self.chat = type("_C", (), {"completions": _FakeCompletions(reply, finish_reason)})()


class _FailingCompletions:
    def create(self, **kwargs):
        raise RuntimeError("simulated OpenAI rate limit / auth error")


class _FailingClient:
    def __init__(self):
        self.chat = type("_C", (), {"completions": _FailingCompletions()})()


def _summarizer(fake_client, **kwargs):
    s = OpenAISummarizer(api_key="fake-key-not-used", **kwargs)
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


def test_default_model_is_gpt_4_1_mini():
    assert DEFAULT_MODEL_ID == "gpt-4.1-mini"
    assert OpenAISummarizer(api_key="x").model_id == "gpt-4.1-mini"


def test_summarize_returns_stripped_content_and_sends_prompts():
    fake = _FakeClient(reply="  Yes, file a SAR.  \n")
    assert _summarize(_summarizer(fake)) == "Yes, file a SAR."
    kwargs = fake.chat.completions.received_kwargs
    system_msg, user_msg = kwargs["messages"]
    assert system_msg["role"] == "system" and "regulatory compliance assistant" in system_msg["content"]
    assert "31 CFR 1020.320" in user_msg["content"]


def test_non_reasoning_model_gets_temperature_and_token_cap_only():
    fake = _FakeClient()
    _summarize(_summarizer(fake))
    kwargs = fake.chat.completions.received_kwargs
    assert kwargs["temperature"] == 0.2
    assert kwargs["max_completion_tokens"] == 1200
    assert "reasoning_effort" not in kwargs
    assert "max_tokens" not in kwargs


@pytest.mark.parametrize("model", ["gpt-5-nano", "gpt-5-mini", "o3-mini", "o4-mini"])
def test_reasoning_model_omits_temperature_and_sends_reasoning_effort(monkeypatch, model):
    monkeypatch.delenv("OPENAI_REASONING_EFFORT", raising=False)
    fake = _FakeClient()
    _summarizer(fake, model_id=model).chat("sys", "user")
    kwargs = fake.chat.completions.received_kwargs
    assert "temperature" not in kwargs
    assert kwargs["reasoning_effort"] == "minimal"
    assert kwargs["max_completion_tokens"] == 1200


def test_reasoning_effort_comes_from_env(monkeypatch):
    monkeypatch.setenv("OPENAI_REASONING_EFFORT", "low")
    fake = _FakeClient()
    _summarizer(fake, model_id="gpt-5-nano").chat("sys", "user")
    assert fake.chat.completions.received_kwargs["reasoning_effort"] == "low"


def test_respond_ungrounded_uses_ungrounded_prompt_and_no_evidence():
    from llm_prompts import UNGROUNDED_SYSTEM_PROMPT

    fake = _FakeClient(reply="Hello!")
    assert _summarizer(fake).respond_ungrounded("hi") == "Hello!"
    system_msg, user_msg = fake.chat.completions.received_kwargs["messages"]
    assert system_msg["content"] == UNGROUNDED_SYSTEM_PROMPT
    assert "31 CFR" not in user_msg["content"]


def test_chat_passes_callers_own_prompts():
    fake = _FakeClient(reply="ok")
    assert _summarizer(fake).chat("my system", "my user") == "ok"
    system_msg, user_msg = fake.chat.completions.received_kwargs["messages"]
    assert system_msg["content"] == "my system" and user_msg["content"] == "my user"


def test_usage_totals_accumulate_across_calls():
    s = _summarizer(_FakeClient())
    s.chat("a", "b")
    s.chat("a", "b")
    assert s.usage_totals == {"prompt_tokens": 20, "completion_tokens": 10, "calls": 2}


@pytest.mark.parametrize("call", ["summarize", "respond_ungrounded", "chat"])
def test_sdk_failure_raises_openai_unavailable(call):
    s = _summarizer(_FailingClient())
    with pytest.raises(OpenAIUnavailable):
        if call == "summarize":
            _summarize(s)
        elif call == "respond_ungrounded":
            s.respond_ungrounded("hi")
        else:
            s.chat("a", "b")


@pytest.mark.parametrize("call", ["summarize", "respond_ungrounded", "chat"])
def test_empty_content_raises_openai_unavailable(call):
    s = _summarizer(_FakeClient(reply="  "))
    with pytest.raises(OpenAIUnavailable, match="empty"):
        if call == "summarize":
            _summarize(s)
        elif call == "respond_ungrounded":
            s.respond_ungrounded("hi")
        else:
            s.chat("a", "b")


@pytest.mark.parametrize("call", ["summarize", "respond_ungrounded", "chat"])
def test_truncated_answer_raises_openai_unavailable(call):
    s = _summarizer(_FakeClient(reply="Kubernetes is a", finish_reason="length"))
    with pytest.raises(OpenAIUnavailable, match="length"):
        if call == "summarize":
            _summarize(s)
        elif call == "respond_ungrounded":
            s.respond_ungrounded("hi")
        else:
            s.chat("a", "b")


def test_missing_api_key_raises_openai_unavailable(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    s = OpenAISummarizer(api_key=None)
    with pytest.raises(OpenAIUnavailable, match="OPENAI_API_KEY"):
        s.chat("a", "b")


def test_chat_records_generation_with_model_and_usage(monkeypatch, fake_langfuse):
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk-test")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk-test")
    _summarizer(_FakeClient(reply="hi")).chat("a", "b")
    span_open = [c for c in fake_langfuse.calls if c["type"] == "span_open"][0]
    span_update = [c for c in fake_langfuse.calls if c["type"] == "span_update"][0]
    assert span_open["as_type"] == "generation"
    assert span_open["name"] == "openai-chat"
    assert span_open["model"] == "gpt-4.1-mini"
    assert span_update["usage_details"] == {"input": 10, "output": 5, "total": 15}


def test_agents_degrade_when_openai_is_unavailable(tmp_path):
    """A domain agent must catch OpenAIUnavailable and fall back, not raise."""
    from calendar_agent import CalendarAgentGraph
    from calendar_store import CalendarStore

    class _Down:
        model_id = "down"

        def chat(self, *a, **k):
            raise OpenAIUnavailable("simulated outage")

    agent = CalendarAgentGraph(llm=_Down(), calendar_store=CalendarStore(path=tmp_path / "cal.json"))
    result = agent.handle("book a meeting with Jane tomorrow at 2pm")
    assert isinstance(result.answer, str) and result.answer


def test_planner_degrades_when_openai_is_unavailable():
    from planner_agent import PlannerGraph

    class _Down:
        model_id = "down"

        def chat(self, *a, **k):
            raise OpenAIUnavailable("simulated outage")

    result = PlannerGraph(llm=_Down()).handle("what is a CTR?")
    assert result.subtasks
