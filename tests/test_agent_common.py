"""Tests for agent_common's Langfuse helpers — get_langfuse_handler(),
traced_invocation(), and flush_langfuse() — the opt-in tracing/
observability layer shared by all four agents. default_llm()/log_step()
already have their coverage spread across each agent's own test file
(see write-compliance-tests); these are pure env-var -> handler/None
(or context-manager/flush) logic independent of which agent calls
them, so they get their own file here instead of being duplicated four
times. Uses the fake `langfuse` package from conftest.py's
`fake_langfuse` fixture (Python SDK v5 API — `langfuse.langchain.
CallbackHandler`, `langfuse.get_client()`, `langfuse.
propagate_attributes()` — not the deprecated v2
`langfuse.callback.CallbackHandler`).
"""
import sys

import pytest

from agent_common import (
    flush_langfuse,
    get_langfuse_handler,
    traced_generation,
    traced_invocation,
)


def _clear_langfuse_env(monkeypatch):
    for var in ("LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY", "LANGFUSE_HOST", "LANGFUSE_BASE_URL"):
        monkeypatch.delenv(var, raising=False)


def _set_langfuse_keys(monkeypatch):
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk-test")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk-test")


# --- get_langfuse_handler() -------------------------------------------------


def test_returns_none_when_keys_unset(monkeypatch):
    _clear_langfuse_env(monkeypatch)
    assert get_langfuse_handler() is None


def test_returns_none_when_only_public_key_set(monkeypatch):
    _clear_langfuse_env(monkeypatch)
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk-test")
    assert get_langfuse_handler() is None


def test_returns_none_when_only_secret_key_set(monkeypatch):
    _clear_langfuse_env(monkeypatch)
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk-test")
    assert get_langfuse_handler() is None


def test_returns_none_when_package_not_installed(monkeypatch):
    _clear_langfuse_env(monkeypatch)
    _set_langfuse_keys(monkeypatch)
    monkeypatch.setitem(sys.modules, "langfuse", None)
    monkeypatch.setitem(sys.modules, "langfuse.langchain", None)
    assert get_langfuse_handler() is None


def test_builds_handler_with_keys_set(monkeypatch, fake_langfuse):
    _clear_langfuse_env(monkeypatch)
    _set_langfuse_keys(monkeypatch)

    handler = get_langfuse_handler()

    # v5 CallbackHandler takes no credentials — the singleton client
    # (langfuse.get_client()) reads LANGFUSE_PUBLIC_KEY/SECRET_KEY/
    # BASE_URL from the environment itself.
    assert isinstance(handler, fake_langfuse.handler_cls)


def test_read_fresh_not_cached(monkeypatch, fake_langfuse):
    """Mirrors default_llm()'s own fresh-read test — toggling the env
    vars between calls in the same process must actually take effect."""
    _clear_langfuse_env(monkeypatch)
    assert get_langfuse_handler() is None

    _set_langfuse_keys(monkeypatch)
    assert get_langfuse_handler() is not None


# --- traced_invocation() ----------------------------------------------------


def test_traced_invocation_is_noop_when_handler_none():
    with traced_invocation(None, "SomeAgent", ["tag"], {"query": "x"}) as (config, set_answer):
        assert config is None
        set_answer("an answer")  # must not raise


def test_traced_invocation_opens_span_and_propagates_attributes(monkeypatch, fake_langfuse):
    _clear_langfuse_env(monkeypatch)
    _set_langfuse_keys(monkeypatch)
    handler = get_langfuse_handler()

    with traced_invocation(handler, "ComplianceAgentGraph", ["compliance"], {"query": "a SAR question"}) as (
        config,
        set_answer,
    ):
        assert config == {"callbacks": [handler]}
        set_answer("the final answer")

    assert fake_langfuse.calls == [
        {"type": "propagate_attributes", "trace_name": "ComplianceAgentGraph", "tags": ["compliance"]},
        {
            "type": "span_open",
            "as_type": "span",
            "name": "ComplianceAgentGraph",
            "input": {"query": "a SAR question"},
            "model": None,
        },
        {"type": "span_update", "output": {"answer": "the final answer"}, "usage_details": None},
    ]


def test_traced_invocation_is_noop_when_already_nested(monkeypatch, fake_langfuse):
    """Regression test for a real trace-tree audit finding: when
    OrchestratorGraph dispatches into a domain agent, that agent's own
    traced_invocation() must be a no-op (no manual span, no fresh
    `callbacks`) — LangChain's ambient callback inheritance from the
    outer call already traces the nested graph, correctly nested under
    the Orchestrator's own `dispatch` node. A second, freshly-built
    `callbacks=[handler]` double-recorded every node as flattened,
    duplicate observations; a manual span here showed up as a
    disconnected sibling rather than actually wrapping anything, since
    LangChain's ambient inheritance can't see it. Only the outermost
    call gets a manual span, a fresh `callbacks` list, and a
    `propagate_attributes()` call."""
    _clear_langfuse_env(monkeypatch)
    _set_langfuse_keys(monkeypatch)
    handler = get_langfuse_handler()

    with traced_invocation(handler, "OrchestratorGraph", ["orchestrator"], {"query": "q"}) as (
        outer_config,
        outer_set_answer,
    ):
        assert outer_config == {"callbacks": [handler]}
        with traced_invocation(handler, "ComplianceAgentGraph", ["compliance"], {"query": "sub"}) as (
            inner_config,
            inner_set_answer,
        ):
            assert inner_config is None
            inner_set_answer("sub answer")  # must not raise
        outer_set_answer("final answer")

    assert fake_langfuse.calls == [
        {"type": "propagate_attributes", "trace_name": "OrchestratorGraph", "tags": ["orchestrator"]},
        {
            "type": "span_open",
            "as_type": "span",
            "name": "OrchestratorGraph",
            "input": {"query": "q"},
            "model": None,
        },
        {"type": "span_update", "output": {"answer": "final answer"}, "usage_details": None},
    ]


# --- traced_generation() -----------------------------------------------------


def test_traced_generation_is_noop_when_keys_unset(monkeypatch):
    _clear_langfuse_env(monkeypatch)
    with traced_generation("groq-summarize", "openai/gpt-oss-20b", {"user": "x"}) as generation:
        assert generation is None


def test_traced_generation_is_noop_when_package_not_installed(monkeypatch):
    _clear_langfuse_env(monkeypatch)
    _set_langfuse_keys(monkeypatch)
    monkeypatch.setitem(sys.modules, "langfuse", None)
    with traced_generation("groq-summarize", "openai/gpt-oss-20b", {"user": "x"}) as generation:
        assert generation is None


def test_traced_generation_opens_generation_span_with_model_and_input(monkeypatch, fake_langfuse):
    _clear_langfuse_env(monkeypatch)
    _set_langfuse_keys(monkeypatch)

    with traced_generation(
        "groq-summarize", "openai/gpt-oss-20b", {"system": "sys", "user": "do we need a SAR?"}
    ) as generation:
        assert generation is not None
        generation.update(output="Yes.", usage_details={"input": 10, "output": 5, "total": 15})

    assert fake_langfuse.calls == [
        {
            "type": "span_open",
            "as_type": "generation",
            "name": "groq-summarize",
            "input": {"system": "sys", "user": "do we need a SAR?"},
            "model": "openai/gpt-oss-20b",
        },
        {
            "type": "span_update",
            "output": "Yes.",
            "usage_details": {"input": 10, "output": 5, "total": 15},
        },
    ]


# --- flush_langfuse() --------------------------------------------------------


def test_flush_is_noop_when_keys_unset(monkeypatch, fake_langfuse):
    _clear_langfuse_env(monkeypatch)
    flush_langfuse()
    assert fake_langfuse.calls == []


def test_flush_is_noop_when_package_not_installed(monkeypatch):
    _clear_langfuse_env(monkeypatch)
    _set_langfuse_keys(monkeypatch)
    monkeypatch.setitem(sys.modules, "langfuse", None)
    flush_langfuse()  # must not raise


def test_flush_calls_client_flush_when_configured(monkeypatch, fake_langfuse):
    _clear_langfuse_env(monkeypatch)
    _set_langfuse_keys(monkeypatch)

    flush_langfuse()

    assert fake_langfuse.calls == [{"type": "flush"}]


# --- Issue #38: placeholder stripping in prose -------------------------------


def test_strip_prose_placeholders_removes_your_name_but_keeps_links_and_citations():
    from agent_common import strip_prose_placeholders

    assert strip_prose_placeholders("Thanks,\n[Your Name]") == "Thanks,"
    assert strip_prose_placeholders("Best [Recipient], hi") == "Best , hi"
    text = "See [FinCEN guidance](https://fincen.gov) and note [1]."
    assert strip_prose_placeholders(text) == text
    assert strip_prose_placeholders("") == ""


# --- #30: earlier-turn context helpers -----------------------------------------


def test_quote_in_ignores_case_and_whitespace_and_never_raises():
    from agent_common import quote_in

    assert quote_in("The  Second\nMeeting", "who is the second meeting with")
    assert not quote_in("", "anything") and not quote_in("   ", "anything")
    assert not quote_in("tomorrow", "today only", "next week")
    assert quote_in("tomorrow", "x", "see you TOMORROW")
    assert quote_in(None, "x") is False  # non-strings never raise
    quote_in(["tomorrow"], "tomorrow")


def test_context_block_is_empty_without_context():
    from agent_common import context_block

    assert context_block("") == "" and context_block(None) == "" and context_block("   ") == ""
    assert context_block("User: hi\nAssistant: hello").startswith("Earlier conversation")
