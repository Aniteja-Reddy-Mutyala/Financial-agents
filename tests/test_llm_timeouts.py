"""Request timeouts on every outbound LLM / embedding client — mocked, no
network, no cost. A hung call must become the client's typed *Unavailable
(which every caller already turns into its static fallback), not a frozen
chat. See src/llm_timeouts.py for the policy and numbers."""
import types

import httpx
import pytest

import agents
import llm_timeouts as lt
from agents import ComplianceAgentGraph
from anthropic_llm import AnthropicSummarizer, AnthropicUnavailable
from bedrock_embeddings import BedrockEmbedder, BedrockEmbeddingUnavailable
from bedrock_llm import BedrockSummarizer, BedrockUnavailable
from groq_llm import GroqSummarizer, GroqUnavailable
from openai_llm import OpenAISummarizer, OpenAIUnavailable


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for k in ("LLM_REQUEST_TIMEOUT", "LLM_CONNECT_TIMEOUT", "EMBEDDING_REQUEST_TIMEOUT"):
        monkeypatch.delenv(k, raising=False)


def _req():
    return httpx.Request("POST", "http://127.0.0.1:1/x")


# ---- helper: env override, bad values, error classification ----

def test_defaults():
    assert lt.request_timeout() == 60.0
    assert lt.connect_timeout() == 10.0
    assert lt.embedding_timeout() == 15.0


def test_env_override(monkeypatch):
    monkeypatch.setenv("LLM_REQUEST_TIMEOUT", "30")
    monkeypatch.setenv("LLM_CONNECT_TIMEOUT", "2.5")
    monkeypatch.setenv("EMBEDDING_REQUEST_TIMEOUT", "7")
    assert (lt.request_timeout(), lt.connect_timeout(), lt.embedding_timeout()) == (30.0, 2.5, 7.0)
    t = lt.sdk_timeout(__import__("anthropic"))
    assert (t.read, t.connect, t.write, t.pool) == (30.0, 2.5, 30.0, 30.0)


@pytest.mark.parametrize("bad", ["abc", "", "  ", "0", "-5", "nan", "inf", "-inf"])
def test_bad_env_values_fall_back_to_default(monkeypatch, bad):
    for k in ("LLM_REQUEST_TIMEOUT", "LLM_CONNECT_TIMEOUT", "EMBEDDING_REQUEST_TIMEOUT"):
        monkeypatch.setenv(k, bad)
    assert lt.request_timeout() == 60.0
    assert lt.connect_timeout() == 10.0
    assert lt.embedding_timeout() == 15.0
    lt.sdk_timeout(__import__("anthropic"))
    lt.boto_config()


def test_boto_config_values():
    c = lt.boto_config()
    assert (c.connect_timeout, c.read_timeout) == (10.0, 60.0)
    assert c.retries == {"total_max_attempts": 2, "mode": "standard"}
    assert lt.boto_config(read_timeout=3).read_timeout == 3


def test_is_timeout_error_classification():
    import anthropic
    import groq
    import openai
    from botocore.exceptions import ConnectTimeoutError, ReadTimeoutError

    for exc in (
        anthropic.APITimeoutError(request=_req()),
        openai.APITimeoutError(request=_req()),
        groq.APITimeoutError(request=_req()),
        httpx.ReadTimeout("x"),
        ReadTimeoutError(endpoint_url="http://x"),
        ConnectTimeoutError(endpoint_url="http://x"),
        TimeoutError("x"),
    ):
        assert lt.is_timeout_error(exc), exc
        assert not lt.not_a_timeout(exc)
    wrapped = RuntimeError("wrapper")
    wrapped.__cause__ = ReadTimeoutError(endpoint_url="http://x")
    assert lt.is_timeout_error(wrapped)
    assert lt.not_a_timeout(RuntimeError("boom"))
    assert lt.not_a_timeout(anthropic.APIConnectionError(request=_req()))


# ---- constructor kwargs ----

def _recorder():
    class R:
        kwargs = None

        def __init__(self, **kw):
            type(self).kwargs = kw

    return R


def test_anthropic_client_gets_timeout_and_bounded_retries(monkeypatch):
    import anthropic

    R = _recorder()
    monkeypatch.setattr(anthropic, "Anthropic", R)
    monkeypatch.setenv("LLM_REQUEST_TIMEOUT", "42")
    AnthropicSummarizer(api_key="k").client
    assert R.kwargs["timeout"].read == 42.0 and R.kwargs["timeout"].connect == 10.0
    assert R.kwargs["max_retries"] == lt.SDK_MAX_RETRIES == 1


def test_openai_client_gets_timeout_and_bounded_retries(monkeypatch):
    import openai

    R = _recorder()
    monkeypatch.setattr(openai, "OpenAI", R)
    OpenAISummarizer(api_key="k").client
    assert R.kwargs["timeout"].read == 60.0 and R.kwargs["max_retries"] == 1


def test_groq_client_gets_timeout_and_bounded_retries(monkeypatch):
    import groq

    R = _recorder()
    monkeypatch.setattr(groq, "Groq", R)
    GroqSummarizer(api_key="k").client
    assert R.kwargs["timeout"].read == 60.0 and R.kwargs["max_retries"] == 1


def test_bedrock_llm_gets_boto_config(monkeypatch):
    import langchain_aws

    R = _recorder()
    monkeypatch.setattr(langchain_aws, "ChatBedrockConverse", R)
    monkeypatch.setenv("LLM_REQUEST_TIMEOUT", "33")
    BedrockSummarizer().llm
    cfg = R.kwargs["config"]
    assert (cfg.connect_timeout, cfg.read_timeout) == (10.0, 33.0)
    assert cfg.retries["total_max_attempts"] == 2


def test_titan_embeddings_get_short_boto_config(monkeypatch):
    import langchain_aws

    R = _recorder()
    monkeypatch.setattr(langchain_aws, "BedrockEmbeddings", R)
    BedrockEmbedder().client
    cfg = R.kwargs["config"]
    assert (cfg.connect_timeout, cfg.read_timeout) == (10.0, 15.0)
    assert cfg.retries["total_max_attempts"] == 2


def test_reasoning_copies_inherit_the_timeout(monkeypatch):
    import anthropic

    R = _recorder()
    monkeypatch.setattr(anthropic, "Anthropic", R)
    monkeypatch.setattr(agents, "answer_reasoning_effort", lambda model_id=None: "off")
    monkeypatch.setenv("LLM_REQUEST_TIMEOUT", "25")
    base = AnthropicSummarizer(api_key="k")
    copy = agents._answer_llm(base)
    assert copy is not base
    copy.client
    assert R.kwargs["timeout"].read == 25.0 and R.kwargs["max_retries"] == 1


# ---- a timeout becomes the typed Unavailable, once, and is not re-retried ----

class _Raiser:
    def __init__(self, exc):
        self.exc = exc
        self.calls = 0

    def raise_it(self, *a, **k):
        self.calls += 1
        raise self.exc


def _anthropic_with(exc):
    r = _Raiser(exc)
    s = AnthropicSummarizer(api_key="k")
    s._client = types.SimpleNamespace(messages=types.SimpleNamespace(create=r.raise_it))
    return s, r


def _chat_completions_with(cls, exc):
    r = _Raiser(exc)
    s = cls(api_key="k")
    s._client = types.SimpleNamespace(
        chat=types.SimpleNamespace(completions=types.SimpleNamespace(create=r.raise_it))
    )
    return s, r


def test_anthropic_timeout_becomes_unavailable_without_retry_loop():
    import anthropic

    s, r = _anthropic_with(anthropic.APITimeoutError(request=_req()))
    with pytest.raises(AnthropicUnavailable):
        s.chat("sys", "hi")
    assert r.calls == 1  # not retried by retry_with_backoff


def test_non_timeout_error_is_still_retried():
    s, r = _anthropic_with(RuntimeError("connection reset"))
    with pytest.raises(AnthropicUnavailable):
        s.chat("sys", "hi")
    assert r.calls == 4  # unchanged retry behaviour for other errors


def test_openai_timeout_becomes_unavailable_without_retry_loop():
    import openai

    s, r = _chat_completions_with(OpenAISummarizer, openai.APITimeoutError(request=_req()))
    with pytest.raises(OpenAIUnavailable):
        s.chat("sys", "hi")
    assert r.calls == 1


@pytest.mark.parametrize("method", ["chat", "respond_ungrounded", "summarize"])
def test_groq_timeout_becomes_unavailable_without_retry_loop(method):
    import groq

    s, r = _chat_completions_with(GroqSummarizer, groq.APITimeoutError(request=_req()))
    with pytest.raises(GroqUnavailable):
        if method == "chat":
            s.chat("sys", "hi")
        elif method == "respond_ungrounded":
            s.respond_ungrounded("hi")
        else:
            s.summarize("q", "i", [{"source_id": "a", "title": "t", "text": "x"}])
    assert r.calls == 1


@pytest.mark.parametrize("which", ["read", "connect"])
def test_bedrock_llm_timeout_becomes_unavailable_without_retry_loop(which):
    from botocore.exceptions import ConnectTimeoutError, ReadTimeoutError

    exc = (ReadTimeoutError if which == "read" else ConnectTimeoutError)(endpoint_url="http://x")

    class _LLM:
        calls = 0

        def invoke(self, messages):
            type(self).calls += 1
            raise exc

    s = BedrockSummarizer()
    s._llm = _LLM()
    with pytest.raises(BedrockUnavailable):
        s.chat("sys", "hi")
    assert _LLM.calls == 1


def test_titan_timeout_becomes_unavailable_and_is_not_throttle_retried():
    from botocore.exceptions import ReadTimeoutError

    class _C:
        calls = 0

        def embed_query(self, text):
            type(self).calls += 1
            raise ReadTimeoutError(endpoint_url="http://x")

    e = BedrockEmbedder()
    e._client = _C()
    with pytest.raises(BedrockEmbeddingUnavailable):
        e.embed_query("timeout-test-query-unique")
    assert _C.calls == 1


# ---- the agent degrades to its static fallback instead of raising ----

class _EmptyRetriever:
    def search(self, query, top_k=3, **_bias):
        return []


def test_handle_returns_static_fallback_when_the_llm_call_times_out():
    import anthropic

    s, r = _anthropic_with(anthropic.APITimeoutError(request=_req()))
    agent = ComplianceAgentGraph(llm=s, retriever=_EmptyRetriever())
    result = agent.handle("do we need to file a SAR for this wire transfer")
    assert "human compliance officer" in result.answer
    assert any("LLM unavailable" in line for line in result.trace)
    assert r.calls == 1


# ---- the REAL SDK constructors accept what we pass (stubs once hid an httpx vs
# httpx2 TypeError; building a client makes no network call) ----

@pytest.mark.parametrize("cls", [AnthropicSummarizer, OpenAISummarizer, GroqSummarizer])
def test_real_sdk_clients_construct_with_the_timeout(monkeypatch, cls):
    monkeypatch.setenv("LLM_REQUEST_TIMEOUT", "21")
    client = cls(api_key="k").client
    assert client.timeout.read == 21.0 and client.timeout.connect == 10.0
    assert client.max_retries == 1


def test_real_boto_clients_construct_with_the_config(monkeypatch):
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "test")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "test")
    monkeypatch.setenv("AWS_DEFAULT_REGION", "us-east-1")
    cfg = BedrockSummarizer().llm.client.meta.config
    assert (cfg.connect_timeout, cfg.read_timeout) == (10.0, 60.0)
    cfg = BedrockEmbedder().client.client.meta.config
    assert (cfg.connect_timeout, cfg.read_timeout) == (10.0, 15.0)
