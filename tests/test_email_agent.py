"""Full-graph integration tests for EmailAgentGraph with a fake LLM and
a real EmailStore on a tmp_path file (no network calls, no AWS cost,
never the real data/emails.json) — tests the graph's PLUMBING (intent
routing, parse-failure/synthesize-failure fallbacks, store-failure
fallbacks), not real NL understanding. Mirrors
test_calendar_agent.py's/test_research_agent.py's pattern.
"""
import json

import pytest

from email_agent import EmailAgentGraph, _default_llm
from email_store import EmailStore


class _FakeChatSummarizer:
    """Stands in for BedrockSummarizer/GroqSummarizer — same .chat()
    interface, no network."""

    model_id = "fake-test-model"

    def __init__(self, replies=None):
        # replies: list of strings returned in call order, or a single
        # string reused for every call.
        self.replies = replies
        self.calls = []
        self._call_index = 0

    def chat(self, system_prompt, user_message):
        self.calls.append({"system_prompt": system_prompt, "user_message": user_message})
        if isinstance(self.replies, list):
            reply = self.replies[self._call_index]
            self._call_index += 1
            return reply
        return self.replies or "fake synthesized answer"


class _FailingChatSummarizer:
    model_id = "fake-test-model"

    def __init__(self, exc):
        self.exc = exc
        self.calls = []

    def chat(self, system_prompt, user_message):
        self.calls.append({"system_prompt": system_prompt, "user_message": user_message})
        raise self.exc


def _parse_reply(intent, to="jane@example.com", subject="Q3 numbers", body="See attached.", query="", folder="inbox"):
    return json.dumps({
        "intent": intent,
        "to": to,
        "subject": subject,
        "body": body,
        "query": query,
        "folder": folder,
    })


@pytest.fixture
def store(tmp_path):
    return EmailStore(tmp_path / "emails.json")


# --- Send --------------------------------------------------------------


def test_send_stores_in_sent_folder(store):
    fake_llm = _FakeChatSummarizer(replies=[_parse_reply("send"), "Sent it."])
    agent = EmailAgentGraph(llm=fake_llm, email_store=store)

    result = agent.handle("send Jane an email about the Q3 numbers")

    assert result.result["sent_email"]["to"] == "jane@example.com"
    assert store.list_emails("sent")[0]["subject"] == "Q3 numbers"
    assert result.answer == "Sent it."


def test_send_does_not_touch_inbox(store):
    fake_llm = _FakeChatSummarizer(replies=[_parse_reply("send"), "Sent it."])
    agent = EmailAgentGraph(llm=fake_llm, email_store=store)

    agent.handle("send Jane an email about the Q3 numbers")

    assert store.list_emails("inbox") == []


# --- Search --------------------------------------------------------------


def test_search_returns_matching_emails(store):
    store.create_email("inbox", "me@example.com", "jane@example.com", "Q3 numbers", "see attached")
    fake_llm = _FakeChatSummarizer(replies=[_parse_reply("search", query="Q3"), "Found it."])
    agent = EmailAgentGraph(llm=fake_llm, email_store=store)

    result = agent.handle("search my inbox for Q3")

    assert result.result["emails"][0]["subject"] == "Q3 numbers"


def test_search_no_match_returns_empty_list(store):
    fake_llm = _FakeChatSummarizer(replies=[_parse_reply("search", query="nonexistent"), "Nothing found."])
    agent = EmailAgentGraph(llm=fake_llm, email_store=store)

    result = agent.handle("search my inbox for nonexistent")

    assert result.result["emails"] == []


# --- List -----------------------------------------------------------------


def test_list_returns_stored_emails(store):
    store.create_email("sent", "jane@example.com", "me@example.com", "Q3 numbers", "...")
    fake_llm = _FakeChatSummarizer(replies=[_parse_reply("list", folder="sent"), "Here's your sent folder."])
    agent = EmailAgentGraph(llm=fake_llm, email_store=store)

    result = agent.handle("what's in my sent folder")

    assert result.result["emails"][0]["subject"] == "Q3 numbers"
    assert len(fake_llm.calls) == 2


def test_list_defaults_to_inbox_folder_when_unspecified(store):
    store.create_email("inbox", "me@example.com", "jane@example.com", "Hello", "...")
    fake_llm = _FakeChatSummarizer(replies=[_parse_reply("list", folder="")] + ["Here you go."])
    agent = EmailAgentGraph(llm=fake_llm, email_store=store)

    result = agent.handle("what's in my inbox")

    assert result.result["folder"] == "inbox"


# --- Parse failure ----------------------------------------------------------


def test_parse_failure_on_llm_unavailable_uses_static_fallback(store):
    from bedrock_llm import BedrockUnavailable

    fake_llm = _FailingChatSummarizer(exc=BedrockUnavailable("simulated provider outage"))
    agent = EmailAgentGraph(llm=fake_llm, email_store=store)

    result = agent.handle("send something")

    assert "couldn't understand" in result.answer
    assert len(fake_llm.calls) == 1  # never reached synthesize
    assert any("parse failed" in line for line in result.trace)


def test_parse_failure_on_malformed_json_uses_static_fallback(store):
    fake_llm = _FakeChatSummarizer(replies=["not json at all"])
    agent = EmailAgentGraph(llm=fake_llm, email_store=store)

    result = agent.handle("send something")

    assert "couldn't understand" in result.answer


def test_parse_failure_on_unknown_intent_uses_static_fallback(store):
    fake_llm = _FakeChatSummarizer(replies=[json.dumps({"intent": "delete_everything"})])
    agent = EmailAgentGraph(llm=fake_llm, email_store=store)

    result = agent.handle("do something weird")

    assert "couldn't understand" in result.answer


def test_send_with_no_recipient_uses_static_fallback(store):
    fake_llm = _FakeChatSummarizer(replies=[_parse_reply("send", to="")])
    agent = EmailAgentGraph(llm=fake_llm, email_store=store)

    result = agent.handle("send an email about the Q3 numbers")

    assert "couldn't understand" in result.answer
    assert store.list_emails("sent") == []


def test_none_intent_and_hidden_raw_error_email(store):
    # Regression: the parse prompt offers "none" for non-requests (a
    # mis-parsed "!!!" used to be guessed into a real intent), it must land
    # on the friendly static reply, and the raw parse error (which embeds
    # the parsed dict) must be in the trace only, never the answer.
    fake_llm = _FakeChatSummarizer(replies=[json.dumps({"intent": "none"})])
    agent = EmailAgentGraph(llm=fake_llm, email_store=store)

    result = agent.handle("!!!")

    assert "couldn't understand" in result.answer
    assert "reason" not in result.answer and "{" not in result.answer
    assert any("parse error (" in line and "none" in line for line in result.trace)
    assert len(fake_llm.calls) == 1  # never reached synthesize
    assert '"none"' in fake_llm.calls[0]["system_prompt"]


# --- Synthesize failure ------------------------------------------------------


def test_synthesize_llm_failure_falls_back_to_template_with_sent_email(store):
    from groq_llm import GroqUnavailable

    class _FirstOkThenFailing:
        model_id = "fake-test-model"

        def __init__(self):
            self.calls = []

        def chat(self, system_prompt, user_message):
            self.calls.append(user_message)
            if len(self.calls) == 1:
                return _parse_reply("send")
            raise GroqUnavailable("simulated outage")

    agent = EmailAgentGraph(llm=_FirstOkThenFailing(), email_store=store)

    result = agent.handle("send Jane an email about the Q3 numbers")

    assert "Sent 'Q3 numbers'" in result.answer
    assert "Local demo mailbox" in result.answer
    assert any("LLM unavailable" in line for line in result.trace)


# --- Store failure -----------------------------------------------------------


def test_send_store_write_failure_falls_back_to_static_answer(store, monkeypatch):
    def _broken_create_email(*args, **kwargs):
        raise OSError("simulated disk-full error on write")

    monkeypatch.setattr(store, "create_email", _broken_create_email)
    fake_llm = _FakeChatSummarizer(replies=[_parse_reply("send")])
    agent = EmailAgentGraph(llm=fake_llm, email_store=store)

    result = agent.handle("send Jane an email about the Q3 numbers")

    assert "couldn't reach the local mailbox store" in result.answer
    assert len(fake_llm.calls) == 1  # never reached synthesize


def test_search_store_read_failure_falls_back_to_static_answer(tmp_path):
    store_path = tmp_path / "emails.json"
    store_path.write_text("{not valid json!!!")
    store = EmailStore(store_path)
    fake_llm = _FakeChatSummarizer(replies=[_parse_reply("search", query="Q3")])
    agent = EmailAgentGraph(llm=fake_llm, email_store=store)

    result = agent.handle("search my inbox for Q3")

    assert "couldn't reach the local mailbox store" in result.answer
    assert any("mailbox store unavailable" in line for line in result.trace)


def test_list_store_read_failure_falls_back_to_static_answer(tmp_path):
    store_path = tmp_path / "emails.json"
    store_path.write_text("{not valid json!!!")
    store = EmailStore(store_path)
    fake_llm = _FakeChatSummarizer(replies=[_parse_reply("list")])
    agent = EmailAgentGraph(llm=fake_llm, email_store=store)

    result = agent.handle("what's in my inbox")

    assert "couldn't reach the local mailbox store" in result.answer


# --- Provider selection (mirrors test_calendar_agent.py's _default_llm coverage) ---


def test_default_llm_is_bedrock_when_unset(monkeypatch):
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    from bedrock_llm import BedrockSummarizer

    assert isinstance(_default_llm(), BedrockSummarizer)


def test_default_llm_is_groq_when_set(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "groq")
    from groq_llm import GroqSummarizer

    assert isinstance(_default_llm(), GroqSummarizer)


def test_default_llm_is_case_insensitive(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "GROQ")
    from groq_llm import GroqSummarizer

    assert isinstance(_default_llm(), GroqSummarizer)


def test_default_llm_raises_on_unknown_provider(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "something-else")
    with pytest.raises(ValueError):
        _default_llm()


# --- Langfuse tracing wiring (opt-in, additive) -----------------------------
# Core get_langfuse_handler() behavior is covered by test_agent_common.py;
# this confirms EmailAgentGraph actually uses it.


def test_handle_passes_langfuse_callback_when_configured(monkeypatch, fake_langfuse, store):
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk-test")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk-test")

    agent = EmailAgentGraph(llm=_FakeChatSummarizer(), email_store=store)
    assert isinstance(agent.langfuse_handler, fake_langfuse.handler_cls)

    captured = {}

    def _fake_invoke(state, config=None):
        captured["config"] = config
        return {"answer": "the final answer", "trace": []}

    agent.app.invoke = _fake_invoke
    agent.handle("send something")
    assert captured["config"] == {"callbacks": [agent.langfuse_handler]}
    assert fake_langfuse.calls == [
        {"type": "propagate_attributes", "trace_name": "EmailAgentGraph", "tags": ["email"]},
        {
            "type": "span_open",
            "as_type": "span",
            "name": "EmailAgentGraph",
            "input": {"request": "send something"},
            "model": None,
        },
        {"type": "span_update", "output": {"answer": "the final answer"}, "usage_details": None},
    ]
