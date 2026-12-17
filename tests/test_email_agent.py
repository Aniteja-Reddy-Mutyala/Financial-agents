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


@pytest.fixture
def jane_store(tmp_path):
    """A mailbox that already knows Jane's address, so a send to "Jane" or to
    jane@example.com is verified (#117); sends to a bare name with no known address ask instead."""
    s = EmailStore(tmp_path / "emails.json")
    s.create_email("inbox", "me@example.com", "jane@example.com", "Hello", "Hi there")
    s.create_email("inbox", "me@example.com", "sam@example.com", "Hello", "Hi there")
    s.create_email("inbox", "me@example.com", "maria@example.com", "Hello", "Hi there")
    return s


# --- Send --------------------------------------------------------------


def test_send_stores_in_sent_folder(jane_store):
    fake_llm = _FakeChatSummarizer(replies=[_parse_reply("send"), "Sent it."])
    agent = EmailAgentGraph(llm=fake_llm, email_store=jane_store)

    result = agent.handle("send Jane an email about the Q3 numbers")

    assert result.result["sent_email"]["to"] == "jane@example.com"
    assert jane_store.list_emails("sent")[0]["subject"] == "Q3 numbers"
    assert result.answer.startswith("Sent it.")
    assert jane_store.list_emails("sent")[0]["body"] in result.answer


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

    # #30: a send with no recipient asks who, instead of the generic "rephrase".
    assert "Who should I send this to" in result.answer and "rephrase" not in result.answer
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


def test_synthesize_llm_failure_falls_back_to_template_with_sent_email(jane_store):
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

    agent = EmailAgentGraph(llm=_FirstOkThenFailing(), email_store=jane_store)

    result = agent.handle("send Jane an email about the Q3 numbers")

    assert "Sent 'Q3 numbers'" in result.answer
    assert "Local demo mailbox" in result.answer
    assert any("LLM unavailable" in line for line in result.trace)


# --- Store failure -----------------------------------------------------------


def test_send_store_write_failure_falls_back_to_static_answer(jane_store, monkeypatch):
    def _broken_create_email(*args, **kwargs):
        raise OSError("simulated disk-full error on write")

    monkeypatch.setattr(jane_store, "create_email", _broken_create_email)
    fake_llm = _FakeChatSummarizer(replies=[_parse_reply("send")])
    agent = EmailAgentGraph(llm=fake_llm, email_store=jane_store)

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


# --- Issue #33: folder inference, keyword search, body polish ---------------


def test_what_i_sent_searches_sent_folder_with_keywords(store):
    store.create_email("sent", "jane@example.com", "me@example.com", "Q3 SAR backlog", "14 SARs pending")
    reply = _parse_reply("search", query="what i sent about the SAR backlog", folder="inbox")
    fake_llm = _FakeChatSummarizer(replies=[reply, "Found it."])
    agent = EmailAgentGraph(llm=fake_llm, email_store=store)

    result = agent.handle("can u pull up what i sent about the SAR backlog? want to see exactly what it said")

    assert result.result["folder"] == "sent"
    assert result.result["emails"][0]["subject"] == "Q3 SAR backlog"


def test_search_empty_query_derived_from_request_keywords(store):
    store.create_email("sent", "jane@example.com", "me@example.com", "Q3 SAR backlog", "x")
    fake_llm = _FakeChatSummarizer(replies=[_parse_reply("search", query="", folder="inbox"), "ok"])
    agent = EmailAgentGraph(llm=fake_llm, email_store=store)

    result = agent.handle("find what I sent about SAR backlog")

    assert len(result.result["emails"]) == 1


def test_search_keywords_anded_when_not_a_contiguous_phrase(store):
    store.create_email("sent", "jane@example.com", "me@example.com", "Backlog update", "pending SAR items")
    fake_llm = _FakeChatSummarizer(replies=[_parse_reply("search", query="SAR backlog", folder="sent"), "ok"])
    agent = EmailAgentGraph(llm=fake_llm, email_store=store)

    result = agent.handle("search my sent mail for SAR backlog")

    assert len(result.result["emails"]) == 1


def test_inbox_wording_keeps_inbox(store):
    fake_llm = _FakeChatSummarizer(replies=[_parse_reply("search", query="Q3", folder="inbox"), "ok"])
    agent = EmailAgentGraph(llm=fake_llm, email_store=store)

    assert agent.handle("what did Jane send me about Q3").result["folder"] == "inbox"


def test_send_body_instruction_is_rewritten_with_greeting(store):
    body = "Tell her we have 14 SARs pending and I need her update by EOD Friday."
    fake_llm = _FakeChatSummarizer(replies=[_parse_reply("send", to="jane.cooper@acmebank.com", body=body), "Sent."])
    agent = EmailAgentGraph(llm=fake_llm, email_store=store)

    result = agent.handle("send an email to jane.cooper@acmebank.com ... tell her we have 14 SARs pending")

    stored = store.list_emails("sent")[0]["body"]
    assert stored.startswith("Hi Jane,")
    assert "Tell her" not in stored
    assert "We have 14 SARs pending and I need your update by EOD Friday." in stored
    assert stored.rstrip().endswith("Best regards")
    assert stored in result.answer  # confirmation shows what went out


def test_well_formed_body_not_double_wrapped(jane_store):
    body = "Hello Jane,\n\nPlease review.\n\nThanks,\nMe"
    fake_llm = _FakeChatSummarizer(replies=[_parse_reply("send", body=body), "Sent."])
    agent = EmailAgentGraph(llm=fake_llm, email_store=jane_store)

    agent.handle("send Jane an email")

    assert jane_store.list_emails("sent")[0]["body"] == body


def test_template_fallback_shows_sent_body(jane_store):
    fake_llm = _FakeChatSummarizer(replies=[_parse_reply("send", body="Hi Jane,\n\nNumbers attached.\n\nBest regards")])

    class _OkThenFail(_FakeChatSummarizer):
        def chat(self, sp, um):
            if self.calls:
                from groq_llm import GroqUnavailable
                raise GroqUnavailable("down")
            return super().chat(sp, um)

    llm = _OkThenFail(replies=[_parse_reply("send", body="Hi Jane,\n\nNumbers attached.\n\nBest regards")])
    result = EmailAgentGraph(llm=llm, email_store=jane_store).handle("send Jane the numbers")

    assert "Numbers attached." in result.answer


# --- Issue #38: bodies carry the real content, no placeholders --------------

_MARKER = "\n\nUse the following earlier result as the content this request refers to (do not invent other content):\n"


def _sent_body(store):
    return store.list_emails("sent")[0]["body"]


def test_your_name_placeholder_is_stripped_from_body(jane_store):
    """Regression (#38): "Best, [Your Name]" went out literally."""
    body = "Hi Jane,\n\nThe Q3 review is done.\n\nBest,\n[Your Name]"
    llm = _FakeChatSummarizer(replies=[_parse_reply("send", body=body), "Sent."])

    EmailAgentGraph(llm=llm, email_store=jane_store).handle("send Jane an email about the Q3 review")

    sent = _sent_body(jane_store)
    assert "[" not in sent and "Your Name" not in sent
    assert "The Q3 review is done." in sent


def test_bracketed_numbers_are_not_treated_as_placeholders(jane_store):
    body = "Hi Jane,\n\nSee note [1].\n\nBest regards"
    llm = _FakeChatSummarizer(replies=[_parse_reply("send", body=body), "Sent."])

    EmailAgentGraph(llm=llm, email_store=jane_store).handle("send Jane an email about the note")

    assert "[1]" in _sent_body(jane_store)


def test_attached_earlier_results_become_the_body_when_model_body_is_hollow(jane_store):
    """Regression (#38): body was 'Here's a summary ... [Your Name]' with
    the CTR rule and case number missing, though both were passed as context."""
    request = (
        'email sam the summary (regarding case 7)' + _MARKER
        + "[compliance result]\nThe CTR threshold is $10,000 in cash (31 CFR 1010.311).\n\n"
        + "[case result]\nOpened case #7 (high, BSA)."
    )
    hollow = "Here's a summary of the compliance and case results.\n\nBest,\n[Your Name]"
    llm = _FakeChatSummarizer(replies=[_parse_reply("send", to="sam@example.com", body=hollow), "Sent."])

    EmailAgentGraph(llm=llm, email_store=jane_store).handle(request)

    sent = _sent_body(jane_store)
    assert "The CTR threshold is $10,000 in cash" in sent
    assert "Opened case #7" in sent
    assert "[Your Name]" not in sent and "Here's a summary" not in sent
    assert sent.startswith("Hi Sam,")


def test_attached_results_replace_a_body_that_asks_recipient_for_the_content(jane_store):
    """Regression (#38): body asked Maria to "provide the full explanation"."""
    request = "email Maria the full explanation" + _MARKER + "[compliance result]\nStructuring means splitting deposits to evade CTRs."
    inverted = "Hi Maria,\n\nCould you please provide the full explanation?\n\nBest regards"
    llm = _FakeChatSummarizer(replies=[_parse_reply("send", to="maria@example.com", body=inverted), "Sent."])

    EmailAgentGraph(llm=llm, email_store=jane_store).handle(request)

    sent = _sent_body(jane_store)
    assert "Structuring means splitting deposits to evade CTRs." in sent
    assert "provide the full explanation" not in sent


def test_dictated_message_is_used_not_a_padded_paraphrase(jane_store):
    """Regression (#38): "confirmed for tomorrow 10am" was dropped."""
    drifted = "Hi Jane,\n\nThank you for your time. Let's discuss the meeting.\n\nBest, [Your Name]"
    llm = _FakeChatSummarizer(replies=[_parse_reply("send", to="Jane", body=drifted), "Sent."])

    EmailAgentGraph(llm=llm, email_store=jane_store).handle("just email Jane that our meeting is confirmed for tomorrow 10am")

    sent = _sent_body(jane_store)
    assert "Our meeting is confirmed for tomorrow 10am." in sent
    assert "Thank you" not in sent and "[" not in sent
    assert sent.startswith("Hi Jane,")


def test_dictated_resignation_is_not_padded_and_role_mailbox_not_called_ceo(store):
    """Regression (#38): body got "Thank you for everything" and "Hi Ceo"."""
    padded = "Hi Ceo,\n\nI resign. Thank you for everything.\n\nBest regards"
    llm = _FakeChatSummarizer(replies=[_parse_reply("send", to="ceo@example.com", body=padded), "Sent."])

    EmailAgentGraph(llm=llm, email_store=store).handle("send an email to ceo@example.com saying I resign.")

    sent = _sent_body(store)
    assert "I resign." in sent
    assert "Thank you" not in sent and "Ceo" not in sent
    assert sent.startswith("Hello,")


def test_third_person_dictation_falls_back_to_model_body(jane_store):
    body = "Hi Jane,\n\nPlease call me when you can.\n\nBest regards"
    llm = _FakeChatSummarizer(replies=[_parse_reply("send", body=body), "Sent."])

    EmailAgentGraph(llm=llm, email_store=jane_store).handle("email Jane that she should call me when she can")

    assert _sent_body(jane_store) == body


def test_hollow_send_with_no_content_still_sends_and_never_raises(jane_store):
    llm = _FakeChatSummarizer(replies=[_parse_reply("send", body=""), "Sent."])

    result = EmailAgentGraph(llm=llm, email_store=jane_store).handle("email Jane")

    assert result.status == "ok"
    assert "[" not in _sent_body(jane_store)


# --- Issue #38: tracker boilerplate never travels into a body ----------------


def test_tracker_disclaimer_and_list_footers_are_scrubbed_from_attached_results(jane_store):
    case_answer = (
        "Here are all cases in the tracker:\nCase #1: Structuring, high priority, open.\n"
        "(Showing 1 of 1 matching cases - narrow by status to see the rest.)\n"
        "This is a local demo case tracker, not a connected real case management system."
    )
    request = "email Maria the case details" + _MARKER + "[case result]\n" + case_answer
    llm = _FakeChatSummarizer(replies=[_parse_reply("send", to="maria@example.com", body="Hi"), "Sent."])

    EmailAgentGraph(llm=llm, email_store=jane_store).handle(request)

    sent = _sent_body(jane_store)
    assert "Case #1: Structuring, high priority, open." in sent
    for leaked in ("local demo", "Showing 1 of 1", "Here are all cases"):
        assert leaked not in sent


def test_showing_n_of_m_fragment_without_cases_word_is_scrubbed(jane_store):
    request = "email Jane the status" + _MARKER + "[case result]\nCase #1 is open. (Showing 1 of 1)"
    llm = _FakeChatSummarizer(replies=[_parse_reply("send", body="x"), "Sent."])

    EmailAgentGraph(llm=llm, email_store=jane_store).handle(request)

    sent = _sent_body(jane_store)
    assert "Case #1 is open." in sent and "Showing" not in sent


def test_model_written_body_is_scrubbed_of_disclaimer_too(jane_store):
    body = "Hi Jane,\n\nCase #2 is escalated. This is a local demo case tracker, not a real one.\n\nBest regards"
    llm = _FakeChatSummarizer(replies=[_parse_reply("send", body=body), "Sent."])

    EmailAgentGraph(llm=llm, email_store=jane_store).handle("send Jane an email about case 2")

    sent = _sent_body(jane_store)
    assert "Case #2 is escalated." in sent and "local demo" not in sent


def test_stray_your_name_in_confirmation_prose_is_stripped(store):
    replies = [_parse_reply("send", body="Hi Jane,\n\nDone.\n\nBest regards"), "Sent to Jane.\n\nBest,\n[Your Name]"]
    llm = _FakeChatSummarizer(replies=replies)

    result = EmailAgentGraph(llm=llm, email_store=store).handle("send Jane an email that it is done")

    assert "[Your Name]" not in result.answer


# --- #48/#51: subject fidelity and previous-answer lead-in ------------------


def test_reply_summary_that_drops_the_re_prefix_is_restored(jane_store):
    llm = _FakeChatSummarizer(replies=[
        _parse_reply("send", subject="Re: Q3 Numbers Update", body="Thanks, I will review."),
        "I replied to Jane about the Q3 Numbers Update. (Local demo mailbox.)",
    ])
    r = EmailAgentGraph(llm=llm, email_store=jane_store).handle("reply to Jane's Q3 email, thanks")
    assert "'Re: Q3 Numbers Update'" not in r.answer and "the Re: Q3 Numbers Update" in r.answer
    assert jane_store.list_emails("sent")[0]["subject"] == "Re: Q3 Numbers Update"


def test_summary_already_naming_exact_subject_or_plain_subject_is_untouched():
    from email_agent import _faithful_subject
    assert _faithful_subject("Sent 'Re: Q3 Update' to Jane", "Re: Q3 Update") == "Sent 'Re: Q3 Update' to Jane"
    assert _faithful_subject("Sent the Q3 Update", "Q3 Update") == "Sent the Q3 Update"
    assert _faithful_subject("", "Re: x") == "" and _faithful_subject("hi", "Re:") == "hi"


def test_previous_answer_lead_in_is_not_carried_into_the_body():
    from email_agent import _scrub_boilerplate
    text = "Regarding your request, here's a comprehensive update:\n\nCase 4 is open.\nCTRs are required above $10,000."
    out = _scrub_boilerplate(text)
    assert "Regarding your request" not in out and "Case 4 is open." in out and "$10,000" in out
    assert "Here's a complete overview" not in _scrub_boilerplate("Here's a complete overview:\nThe rule.")


# --- Issue #33 (reopened): "from or to <address>" searches by party ---------


def _party_reply(party, direction="either", query="", folder="inbox"):
    return json.dumps({
        "intent": "search", "to": "", "subject": "", "body": "", "query": query,
        "party": party, "direction": direction, "folder": folder,
    })


def test_from_or_to_address_searches_both_folders_by_address(store):
    store.create_email("sent", "sam.test@example.com", "me@example.com", "Quarterly review", "done")
    store.create_email("inbox", "me@example.com", "sam.test@example.com", "Re: Quarterly review", "thanks")
    store.create_email("sent", "other@example.com", "me@example.com", "Unrelated", "x")
    fake_llm = _FakeChatSummarizer(replies=[_party_reply("sam.test@example.com"), "Found two."])
    agent = EmailAgentGraph(llm=fake_llm, email_store=store)

    result = agent.handle("any emails from or to sam.test@example.com?")

    assert result.result["folder"] == "all"
    assert {e["subject"] for e in result.result["emails"]} == {"Quarterly review", "Re: Quarterly review"}


def test_party_not_in_request_is_dropped(store):
    store.create_email("sent", "sam.test@example.com", "me@example.com", "Hello", "x")
    reply = _party_reply("sam.test@example.com", query="Hello")
    fake_llm = _FakeChatSummarizer(replies=[reply, "ok"])
    agent = EmailAgentGraph(llm=fake_llm, email_store=store)

    result = agent.handle("search my sent mail for Hello")

    assert result.parsed["party"] == ""
    assert result.result["folder"] == "sent"


def test_party_query_echo_is_cleared_and_direction_respected(store):
    store.create_email("sent", "sam.test@example.com", "me@example.com", "Hello", "x")
    store.create_email("inbox", "me@example.com", "sam.test@example.com", "Hi back", "y")
    reply = _party_reply("sam.test@example.com", direction="to", query="sam.test@example.com")
    fake_llm = _FakeChatSummarizer(replies=[reply, "ok"])
    agent = EmailAgentGraph(llm=fake_llm, email_store=store)

    result = agent.handle("emails to sam.test@example.com")

    assert result.parsed["query"] == ""
    assert [e["subject"] for e in result.result["emails"]] == ["Hello"]


def test_party_with_explicit_folder_keeps_folder(store):
    store.create_email("inbox", "me@example.com", "sam.test@example.com", "Hi back", "y")
    fake_llm = _FakeChatSummarizer(replies=[_party_reply("sam.test@example.com", "from"), "ok"])
    agent = EmailAgentGraph(llm=fake_llm, email_store=store)

    result = agent.handle("anything in my inbox from sam.test@example.com")

    assert result.result["folder"] == "inbox"
    assert len(result.result["emails"]) == 1


def test_missing_party_fields_degrade_to_old_behavior(store):
    store.create_email("sent", "jane@example.com", "me@example.com", "Q3 SAR backlog", "x")
    fake_llm = _FakeChatSummarizer(replies=[_parse_reply("search", query="SAR backlog", folder="sent"), "ok"])
    agent = EmailAgentGraph(llm=fake_llm, email_store=store)

    assert len(agent.handle("search my sent mail for SAR backlog").result["emails"]) == 1

# --- Issue #60: a topic-only email must not promise results it lacks ---------


def _send_reply(body, supplied=None, subject="Audit Results", to="Jane Test"):
    d = {"intent": "send", "to": to, "subject": subject, "body": body, "query": "", "folder": ""}
    if supplied is not None:
        d["supplied_content"] = supplied
    return json.dumps(d)


def _body(store, reply, request):
    agent = EmailAgentGraph(llm=_FakeChatSummarizer(replies=[reply, "Sent."]), email_store=store)
    return agent.handle(request).result["sent_email"]["body"]


def test_topic_only_request_gets_bare_followup_body(jane_store):
    reply = _send_reply("Hi Jane,\n\nI wanted to share the latest audit results with you.\n\nBest,", "none")
    body = _body(jane_store, reply, "email Jane Test about the audit results")
    assert "share the latest" not in body
    assert "follow up with you about audit results" in body
    assert body.startswith("Hi Jane")


def test_empty_or_unfound_supplied_content_is_treated_as_none(jane_store):
    for supplied in ("", "the audit passed", "NONE"):
        reply = _send_reply("Hi Jane,\n\nHere are the audit results.\n\nBest,", supplied)
        body = _body(jane_store, reply, "email Jane Test about the audit results")
        assert "Here are the audit results" not in body


def test_supplied_content_quoted_from_request_keeps_body(jane_store):
    reply = _send_reply("Hi Jane,\n\nThe call moved to 3pm.\n\nBest,", "the call moved to 3pm")
    body = _body(jane_store, reply, "email Jane Test: the call moved to 3pm, please confirm")
    assert "The call moved to 3pm." in body


def test_missing_supplied_content_field_changes_nothing(jane_store):
    reply = _send_reply("Hi Jane,\n\nPlease call me.\n\nBest,", None)
    assert "Please call me." in _body(jane_store, reply, "email Jane Test to call me")


def test_non_string_supplied_content_degrades_to_bare_followup(jane_store):
    reply = _send_reply("Hi Jane,\n\nPlease call me.\n\nBest,", 5)
    assert "Please call me." not in _body(jane_store, reply, "email Jane Test to call me")


def test_attached_results_still_win_over_bare_followup(jane_store):
    reply = _send_reply("Hi Jane,\n\nx\n\nBest,", "none", to="jane@example.com")
    req = (
        "email Jane Test the summary\n\nUse the following earlier result as the content this request refers to "
        "(do not invent other content):\n[compliance result]\nSAR is due in 30 days."
    )
    assert "SAR is due in 30 days." in _body(jane_store, reply, req)


# --- #30: follow-ups. The agent is given one earlier turn as `context` -----------

CONTEXT = "User: find my email to Jane about the Q3 numbers\nAssistant: One email to jane@example.com, subject 'Q3 numbers'."


def _typed_reply(**fields):
    base = {"intent": "search", "to": "", "subject": "", "body": "", "query": "", "party": "", "direction": "either", "folder": "inbox"}
    return json.dumps({**base, **fields})


def test_context_is_put_in_the_parse_prompt_only_when_given(store):
    fake = _FakeChatSummarizer(replies=[_typed_reply(intent="list"), "ok", _typed_reply(intent="list"), "ok"])
    agent = EmailAgentGraph(llm=fake, email_store=store)
    agent.handle("list my inbox")
    agent.handle("list my inbox", context=CONTEXT)
    assert "Earlier conversation" not in fake.calls[0]["user_message"]
    assert CONTEXT in fake.calls[2]["user_message"]


def test_reply_takes_its_recipient_from_the_earlier_turn(store):
    reply = _typed_reply(intent="send", to="jane@example.com", subject="Re: Q3 numbers", supplied_content="actually thursday EOD not friday", body="Actually Thursday EOD, not Friday.")
    agent = EmailAgentGraph(llm=_FakeChatSummarizer(replies=[reply, "Sent."]), email_store=store)

    result = agent.handle("reply to that one, say actually thursday EOD not friday", context=CONTEXT)

    assert result.result["sent_email"]["to"] == "jane@example.com"
    assert [e["to"] for e in store.list_emails("sent")] == ["jane@example.com"]


def test_recipient_in_neither_the_request_nor_the_earlier_turn_sends_nothing(store):
    reply = _typed_reply(intent="send", to="boss@example.com", subject="Re: Q3", body="Thursday.")
    agent = EmailAgentGraph(llm=_FakeChatSummarizer(replies=[reply]), email_store=store)

    result = agent.handle("reply to that one, say thursday", context=CONTEXT)

    assert result.status == "failed" and store.list_emails("sent") == []
    assert "neither the request nor the earlier conversation" in result.parsed["error"]


def test_a_name_in_the_request_expanded_to_an_address_known_to_the_mailbox_counts_with_context(jane_store):
    reply = _typed_reply(intent="send", to="sam@example.com", subject="Hi", supplied_content="the call moved", body="The call moved.")
    agent = EmailAgentGraph(llm=_FakeChatSummarizer(replies=[reply, "Sent."]), email_store=jane_store)

    result = agent.handle("email Sam that the call moved", context=CONTEXT)

    assert result.result["sent_email"]["to"] == "sam@example.com"


def test_an_address_the_text_and_mailbox_do_not_support_is_not_sent_to(store):
    """#117 (was: 'recipient not checked without context'): an invented address is dropped; the agent asks."""
    reply = _typed_reply(intent="send", to="whoever@example.com", subject="Hi", supplied_content="hello", body="Hello.")
    agent = EmailAgentGraph(llm=_FakeChatSummarizer(replies=[reply]), email_store=store)

    result = agent.handle("email someone hello")

    assert store.list_emails("sent") == [] and "address" in result.answer.lower()


def test_party_for_a_pointer_request_may_come_from_the_earlier_turn(store):
    store.create_email("sent", "jane@example.com", "me@example.com", "Q3 numbers", "ready Friday")
    reply = _typed_reply(earlier_email="that last one", query="last one", party="jane@example.com", direction="to")
    agent = EmailAgentGraph(llm=_FakeChatSummarizer(replies=[reply, "It said ready Friday."]), email_store=store)

    result = agent.handle("what did that last one say exactly?", context=CONTEXT)

    assert result.parsed["party"] == "jane@example.com" and result.parsed["query"] == ""
    assert [e["subject"] for e in result.result["emails"]] == ["Q3 numbers"]


def test_party_in_neither_the_request_nor_the_earlier_turn_is_dropped(store):
    store.create_email("sent", "zed@example.com", "me@example.com", "Hello", "x")
    reply = _typed_reply(query="Hello", party="zed@example.com", direction="to", folder="sent")
    agent = EmailAgentGraph(llm=_FakeChatSummarizer(replies=[reply, "ok"]), email_store=store)

    assert agent.handle("search my sent mail for Hello", context=CONTEXT).parsed["party"] == ""


def test_a_pointer_that_is_not_in_the_request_is_ignored_and_malformed_ones_do_not_raise(store):
    store.create_email("sent", "jane@example.com", "me@example.com", "Q3 numbers", "x")
    for bad in ("the moon", ["that one"], 5, None):
        reply = _typed_reply(earlier_email=bad, query="last one", party="jane@example.com", direction="to")
        result = EmailAgentGraph(llm=_FakeChatSummarizer(replies=[reply, "ok"]), email_store=store).handle(
            "show the emails to jane@example.com, last one"
        )
        assert result.parsed["query"] == "last one" and "earlier_email" not in result.parsed


def test_party_search_naming_the_inbox_but_mail_to_someone_else_looks_in_both_folders(store):
    store.create_email("sent", "jane@example.com", "me@example.com", "Q3 numbers", "x")
    reply = _typed_reply(party="Jane", direction="to", folder="inbox")
    result = EmailAgentGraph(llm=_FakeChatSummarizer(replies=[reply, "ok"]), email_store=store).handle("search my inbox for emails to Jane")

    assert result.parsed["folder"] == "all" and len(result.result["emails"]) == 1


def test_party_search_in_the_inbox_for_mail_from_someone_stays_in_the_inbox(store):
    store.create_email("sent", "jane@example.com", "me@example.com", "Sent one", "x")
    reply = _typed_reply(party="Jane", direction="from", folder="inbox")
    result = EmailAgentGraph(llm=_FakeChatSummarizer(replies=[reply, "ok"]), email_store=store).handle("search my inbox for emails from Jane")

    assert result.parsed["folder"] == "inbox" and result.result["emails"] == []


def test_unnamed_folder_search_that_finds_nothing_in_the_default_inbox_tries_both(store):
    # Nova Micro left "Jane" in the query with no party and the default folder.
    store.create_email("sent", "jane@example.com", "me@example.com", "Audit prep agenda", "Hi Jane, the agenda")
    store.create_email("inbox", "me@example.com", "ops@example.com", "Patching", "Saturday")
    result = EmailAgentGraph(llm=_FakeChatSummarizer(replies=[_typed_reply(query="Jane"), "ok"]), email_store=store).handle("show me the emails to Jane")

    assert result.result["folder"] == "all" and [e["subject"] for e in result.result["emails"]] == ["Audit prep agenda"]


def test_unnamed_folder_search_with_inbox_hits_stays_in_the_inbox(store):
    store.create_email("sent", "x@example.com", "me@example.com", "Patching plan", "Saturday")
    store.create_email("inbox", "me@example.com", "ops@example.com", "Patching", "Saturday")
    result = EmailAgentGraph(llm=_FakeChatSummarizer(replies=[_typed_reply(query="Patching"), "ok"]), email_store=store).handle("find the patching email")

    assert result.result["folder"] == "inbox" and len(result.result["emails"]) == 1


def test_named_inbox_search_that_finds_nothing_does_not_widen(store):
    store.create_email("sent", "jane@example.com", "me@example.com", "Audit prep agenda", "Hi Jane")
    result = EmailAgentGraph(llm=_FakeChatSummarizer(replies=[_typed_reply(query="Jane"), "ok"]), email_store=store).handle("search my inbox for Jane")

    assert result.result["folder"] == "inbox" and result.result["emails"] == []


def test_synthesis_gets_the_users_request(store):
    store.create_email("sent", "jane@example.com", "me@example.com", "Q3 numbers", "ready Friday")
    fake = _FakeChatSummarizer(replies=[_typed_reply(party="Jane", direction="to"), "ok"])
    EmailAgentGraph(llm=fake, email_store=store).handle("show me the emails to Jane. what did the last one say?")

    assert "User request: show me the emails to Jane. what did the last one say?" in fake.calls[1]["user_message"]


# --- #106: "who sent the last one?" points at an email already shown ----------


def test_pointer_with_no_party_and_an_empty_search_lists_the_newest_mail(store):
    store.create_email("inbox", "me@example.com", "ops@example.com", "Patch window", "Saturday night.")
    store.create_email("inbox", "me@example.com", "dan@example.com", "Lunch?", "Thursday?")
    reply = _typed_reply(earlier_email="the last one", query="sent")
    fake = _FakeChatSummarizer(replies=[reply, "The last one is from dan@example.com."])
    result = EmailAgentGraph(llm=fake, email_store=store).handle(
        "who sent the last one?", context="Earlier in this same message the user also asked: show me my inbox"
    )

    assert [e["subject"] for e in result.result["emails"]] == ["Lunch?", "Patch window"]
    assert "query" not in result.result and result.result["folder"] == "inbox"
    assert "no emails" not in result.answer.lower()


def test_pointer_not_in_the_request_does_not_trigger_the_listing(store):
    store.create_email("inbox", "me@example.com", "dan@example.com", "Lunch?", "Thursday?")
    reply = _typed_reply(earlier_email="the moon", query="zzzz")
    result = EmailAgentGraph(llm=_FakeChatSummarizer(replies=[reply, "none found"]), email_store=store).handle("find zzzz")
    assert result.result["emails"] == []


def test_a_search_with_a_pointer_that_finds_mail_is_left_alone(store):
    store.create_email("inbox", "me@example.com", "dan@example.com", "Lunch?", "Thursday?")
    store.create_email("inbox", "me@example.com", "ops@example.com", "Patch window", "Saturday.")
    reply = _typed_reply(earlier_email="the last one", query="Patch")
    result = EmailAgentGraph(llm=_FakeChatSummarizer(replies=[reply, "ok"]), email_store=store).handle("show the last one about Patch")
    assert [e["subject"] for e in result.result["emails"]] == ["Patch window"]


# --- #106: "that last one" means the last of the person the earlier part named --


def _jane_and_dan_mail(store):
    store.create_email("sent", "jane@example.com", "me@example.com", "Audit prep agenda", "agenda")
    store.create_email("sent", "jane@example.com", "me@example.com", "Q3 numbers", "reconciliation")
    store.create_email("inbox", "me@example.com", "dan@example.com", "Lunch?", "Thursday?")


def _pointer_search(store, request, context):
    reply = _typed_reply(earlier_email="that last one", query="last one")  # Nova: no party, default inbox
    fake = _FakeChatSummarizer(replies=[reply, "ok"])
    return EmailAgentGraph(llm=fake, email_store=store).handle(request, context=context)


def test_that_last_one_is_the_last_of_the_person_the_earlier_part_named(store):
    _jane_and_dan_mail(store)
    ctx = "Earlier in this same message the user also asked: show me the emails to Jane"
    result = _pointer_search(store, "what did that last one say?", ctx)

    assert [e["subject"] for e in result.result["emails"]] == ["Q3 numbers", "Audit prep agenda"]
    assert result.result["party"] == "jane" and result.result["folder"] == "all"


def test_the_person_can_come_from_the_previous_chat_turn_but_not_the_assistant_reply(store):
    _jane_and_dan_mail(store)
    ctx = "User: show me the emails to Jane\nAssistant: Here are 2 emails. Dan also wrote."
    assert _pointer_search(store, "what did that last one say?", ctx).result["emails"][0]["subject"] == "Q3 numbers"
    only_reply = "User: show me my mail\nAssistant: Jane and Dan both wrote."
    assert _pointer_search(store, "what did that last one say?", only_reply).result["emails"][0]["subject"] == "Lunch?"


def test_two_people_named_earlier_means_no_guess_newest_mail_as_before(store):
    _jane_and_dan_mail(store)
    ctx = "Earlier in this same message the user also asked: show me the emails to Jane and from Dan"
    result = _pointer_search(store, "what did that last one say?", ctx)
    assert result.result["emails"][0]["subject"] == "Lunch?" and "party" not in result.result


def test_a_name_in_the_earlier_part_that_is_not_in_the_mailbox_changes_nothing(store):
    _jane_and_dan_mail(store)
    ctx = "Earlier in this same message the user also asked: show me the emails to Zed"
    assert _pointer_search(store, "what did that last one say?", ctx).result["emails"][0]["subject"] == "Lunch?"


def test_second_person_is_resolved_the_same_way(store):
    _jane_and_dan_mail(store)
    ctx = "Earlier in this same message the user also asked: show me the emails from Dan"
    result = _pointer_search(store, "what did that last one say?", ctx)
    assert [e["subject"] for e in result.result["emails"]] == ["Lunch?"] and result.result["party"] == "dan"


def test_context_party_never_raises_on_a_broken_store(store, monkeypatch):
    monkeypatch.setattr(store, "list_emails", lambda *a, **k: (_ for _ in ()).throw(OSError("boom")))
    ctx = "User: show me the emails to Jane"
    result = _pointer_search(store, "what did that last one say?", ctx)
    assert "error" in result.result and result.answer


# --- List/non-string parse fields (a model returned a list where a string belongs) ---

def _raw_parse(**fields):
    base = {"intent": "send", "to": "jane@example.com", "subject": "S", "body": "Hello", "query": "", "folder": "inbox"}
    base.update(fields)
    return json.dumps(base)


def _agent(tmp_path, reply):
    llm = _FakeChatSummarizer(replies=[reply, "ok"])
    return EmailAgentGraph(llm=llm, email_store=EmailStore(path=str(tmp_path / "emails.json"))), llm


@pytest.mark.parametrize("fields", [
    {"intent": "search", "query": ["audit", "sar"]},
    {"intent": "search", "query": ["audit"], "party": ["Jane"], "folder": ["inbox"]},
    {"intent": "list", "folder": ["sent"]},
    {"intent": "search", "query": None, "party": None},
    {"intent": "send", "body": ["Hi Jane,", "See you at 3."]},
    {"intent": "send", "subject": ["Q3", "numbers"]},
])
def test_list_valued_parse_fields_never_raise(tmp_path, fields):
    agent, _ = _agent(tmp_path, _raw_parse(**fields))
    result = agent.handle("do the email thing")
    assert result.answer


def test_multi_recipient_list_is_joined_and_sent(tmp_path):
    agent, _ = _agent(tmp_path, _raw_parse(to=["dana@example.com", "raj@example.com"], body="The SAR deadline is Friday."))
    agent.handle("email dana@example.com and raj@example.com about the SAR deadline")
    sent = EmailStore(path=str(tmp_path / "emails.json")).list_emails(folder="sent")
    assert sent[0]["to"] == "dana@example.com, raj@example.com"
    assert sent[0]["body"].startswith("Hello,")  # no single first name to greet


def test_multi_recipient_with_context_each_must_be_supported(tmp_path):
    reply = _raw_parse(to=["dana@example.com", "evil@example.com"])
    agent, _ = _agent(tmp_path, reply)
    result = agent.handle("email dana about the deadline", context="user: hi")
    assert "dana@example.com, evil" not in json.dumps(EmailStore(path=str(tmp_path / "emails.json")).list_emails(folder="sent"))
    assert result.answer


@pytest.mark.parametrize("bad", [
    {"to": [{"name": "Dana"}]},
    {"body": {"text": "x"}},
    {"subject": 5},
    {"to": [["a@x.com"]]},
])
def test_malformed_non_text_fields_degrade_to_parse_error(tmp_path, bad):
    agent, llm = _agent(tmp_path, _raw_parse(**bad))
    result = agent.handle("email Jane")
    assert "couldn't understand" in result.answer
    assert EmailStore(path=str(tmp_path / "emails.json")).list_emails(folder="sent") == []
    assert len(llm.calls) == 1  # no extra LLM call


def test_parse_reply_that_is_a_json_list_degrades(tmp_path):
    agent, _ = _agent(tmp_path, json.dumps([{"intent": "send"}]))
    assert "couldn't understand" in agent.handle("email Jane").answer


# --- Issue #117: garbled bodies, dropped question parts, list-as-send, bare names ----------


def _run(store, request, replies, context=""):
    agent = EmailAgentGraph(llm=_FakeChatSummarizer(replies=replies), email_store=store)
    return agent.handle(request, context=context)


def test_dictated_saying_that_body_is_clean_and_question_mark_free(store):
    req = (
        'Hello! Could you please send an email to Test Person (test.person@example.com) with the subject '
        '"QA-TEST weekly update" saying that the vendor review is on track?'
    )
    reply = _send_reply("junk", "that the vendor review is on track", subject="QA-TEST weekly update", to="Test Person")
    r = _run(store, req, [reply, "Done."])
    body = r.result["sent_email"]["body"]
    assert "The vendor review is on track." in body
    assert "?." not in body and "That the" not in body
    assert body.startswith("Hi Test,")


def test_trailing_also_question_is_not_part_of_the_body(store):
    req = "email jane@example.com saying that we meet on Monday. Also who did I send it to?"
    r = _run(store, req, [_send_reply("x", "we meet on Monday", to="jane@example.com"), "Sent."])
    body = r.result["sent_email"]["body"]
    assert "Monday" in body and "who did I" not in body.lower()


def test_bare_name_is_resolved_to_the_address_in_the_request(store):
    req = 'send an email to Test Person (test.person@example.com) saying that all is well'
    r = _run(store, req, [_send_reply("x", "all is well", to="Test Person"), "Sent."])
    assert r.result["sent_email"]["to"] == "test.person@example.com"
    assert "test.person@example.com" in r.answer


def test_bare_name_is_resolved_from_mailbox_history(store):
    store.create_email("sent", "priya.fakeperson@example.com", "me@example.com", "Old", "x")
    r = _run(store, "send it again to her", [_send_reply("x", None, to="Priya Fakeperson"), "Sent."],
             context="User: email Priya Fakeperson\nAssistant: Sent.")
    assert r.result["sent_email"]["to"] == "priya.fakeperson@example.com"


def test_followup_to_a_bare_name_without_address_asks_instead_of_sending(store):
    ctx = "User: open case 32\nAssistant: Opened case 32 for Priya Fakeperson."
    r = _run(store, "send it to Priya Fakeperson", [_send_reply("x", None, to="Priya Fakeperson")], context=ctx)
    assert store.list_emails("sent") == []
    assert "address" in r.answer and "Priya Fakeperson" in r.answer
    assert r.status == "failed"


def test_two_matching_addresses_are_not_guessed(store):
    store.create_email("sent", "sam.a@example.com", "me@example.com", "A", "x")
    store.create_email("sent", "sam.b@example.com", "me@example.com", "B", "x")
    from email_agent import _resolve_recipients
    assert _resolve_recipients("Sam", "email Sam", "", store) == ("Sam", True)


def test_sent_address_is_always_in_the_answer(store):
    r = _run(store, "email jane@example.com that all is well", [_send_reply("x", "all is well", to="jane@example.com"), "Done, it went out."])
    assert "jane@example.com" in r.answer


def test_count_and_list_sent_mail_is_a_list_not_a_send(store):
    for i in range(5):
        store.create_email("sent", f"p{i}@example.com", "me@example.com", f"S{i}", "b")
    req = "Please just show how many emails I sent in total and list the last 3 with recipients."
    for intent in ("none", "send"):
        r = _run(store, req, [_send_reply("x", None, to="") .replace('"send"', f'"{intent}"'), "Five in total."])
        assert r.parsed["intent"] == "list" and r.parsed["folder"] == "sent"
        assert r.result["total"] == 5 and len(r.result["emails"]) == 3
    assert len(store.list_emails("sent", limit=100)) == 5  # nothing was sent


def test_sent_listing_template_fallback_shows_total(store):
    from bedrock_llm import BedrockUnavailable

    class _ParseThenDown(_FakeChatSummarizer):
        def chat(self, system_prompt, user_message):
            if self.calls:
                raise BedrockUnavailable("down")
            return super().chat(system_prompt, user_message)

    for i in range(4):
        store.create_email("sent", f"p{i}@example.com", "me@example.com", f"S{i}", "b")
    agent = EmailAgentGraph(llm=_ParseThenDown(replies=[_send_reply("x", None, to="").replace('"send"', '"none"')]), email_store=store)
    r = agent.handle("list the last 2 emails I sent")
    assert "4 in total, showing 2" in r.answer and "p3@example.com" in r.answer


# --- #115: a draft cue must never send --------------------------------------

@pytest.mark.parametrize("request_text", [
    "draft an email to dana@example.com summarizing the CTR threshold",
    "write up an email to dana@example.com about the audit but don't send it",
    "prepare an email to dana@example.com about the audit",
    "Draft a note to dana@example.com, do not send yet",
    "email dana@example.com about the audit, without sending it",
])
def test_draft_request_never_sends_even_if_model_says_send(tmp_path, request_text):
    agent, llm = _agent(tmp_path, _raw_parse(to="dana@example.com", body="Hi Dana, the CTR threshold is $10,000."))
    result = agent.handle(request_text)
    assert EmailStore(path=str(tmp_path / "emails.json")).list_emails(folder="sent") == []
    assert len(llm.calls) == 1  # no synthesize call that could claim a draft was saved
    assert "Nothing was sent" in result.answer
    assert "saved in your Drafts" not in result.answer
    assert result.status == "failed"


def test_draft_and_send_is_still_a_send(tmp_path):
    agent, _ = _agent(tmp_path, _raw_parse(to="dana@example.com", body="Hi Dana, the audit is done."))
    agent.handle("draft an email to dana@example.com about the audit and send it")
    assert len(EmailStore(path=str(tmp_path / "emails.json")).list_emails(folder="sent")) == 1


def test_plain_send_unaffected_by_draft_gate(tmp_path):
    agent, _ = _agent(tmp_path, _raw_parse(to="dana@example.com", body="Hi Dana, the audit is done."))
    agent.handle("send dana@example.com an email that the audit is done")
    assert len(EmailStore(path=str(tmp_path / "emails.json")).list_emails(folder="sent")) == 1


def test_draft_gate_does_not_hit_search(tmp_path):
    agent, _ = _agent(tmp_path, _raw_parse(intent="search", query="draft"))
    result = agent.handle("find the email with draft in it")
    assert "Nothing was sent" not in result.answer


# --- #115/#117 redo: typed evidence + decision fields, validated in code ------

from email_agent import _is_draft_request  # noqa: E402


def _sent(tmp_path):
    return EmailStore(path=str(tmp_path / "emails.json")).list_emails(folder="sent")


def test_draft_intent_with_a_quote_from_the_request_never_sends(tmp_path):
    req = "just compose something for me to look at to dana@example.com about the audit delay"
    agent, llm = _agent(tmp_path, _raw_parse(intent="draft", draft_evidence="for me to look at", recipient_address="dana@example.com",
                                             address_evidence="dana@example.com"))
    result = agent.handle(req)
    assert _sent(tmp_path) == [] and len(llm.calls) == 1
    assert "Nothing was sent" in result.answer and result.status == "failed"


def test_draft_intent_without_a_real_quote_is_ignored_not_trusted(tmp_path):
    # the model says "draft" but its evidence is not in the request and no keyword cue: the claim is dropped
    agent, _ = _agent(tmp_path, _raw_parse(intent="draft", draft_evidence="please keep this private",
                                           recipient_address="dana@example.com", address_evidence="dana@example.com"))
    agent.handle("email dana@example.com that the audit is done")
    assert len(_sent(tmp_path)) == 1


def test_send_intent_with_verified_draft_evidence_is_blocked(tmp_path):
    agent, _ = _agent(tmp_path, _raw_parse(intent="send", draft_evidence="I'll send it myself later", recipient_address="dana@example.com",
                                           address_evidence="dana@example.com"))
    agent.handle("put something together for dana@example.com, I'll send it myself later")
    assert _sent(tmp_path) == []


def test_keyword_backstop_still_blocks_when_the_model_missed_the_draft(tmp_path):
    agent, _ = _agent(tmp_path, _raw_parse(intent="send", draft_evidence=""))
    agent.handle("email dana@example.com about the audit, do not send yet")
    assert _sent(tmp_path) == []


@pytest.mark.parametrize("text", [
    "Don't forget to send dana@example.com a note that the call moved to 3pm.",
    "do not forget to send dana@example.com the audit summary",
    "Don't hesitate to send dana@example.com the report",
])
def test_dont_forget_to_send_still_sends(tmp_path, text):
    assert not _is_draft_request(text)
    agent, _ = _agent(tmp_path, _raw_parse(recipient_address="dana@example.com", address_evidence="dana@example.com"))
    agent.handle(text)
    assert len(_sent(tmp_path)) == 1


@pytest.mark.parametrize("text", ["don't send it yet", "do not send this", "without sending it", "no need to send"])
def test_real_negations_are_still_draft_cues(text):
    assert _is_draft_request(text)


def test_draft_and_send_it_with_no_evidence_still_sends(tmp_path):
    agent, _ = _agent(tmp_path, _raw_parse(draft_evidence="", recipient_address="dana@example.com", address_evidence="dana@example.com"))
    agent.handle("draft an email to dana@example.com that the call moved and send it right away")
    assert len(_sent(tmp_path)) == 1


def test_draft_does_not_touch_search_or_list(tmp_path):
    agent, _ = _agent(tmp_path, _raw_parse(intent="search", query="audit", draft_evidence="for me to look at"))
    assert "Nothing was sent" not in agent.handle("find the audit email for me to look at").answer


def test_first_turn_bare_name_asks_for_the_address_and_sends_nothing(tmp_path):
    agent, llm = _agent(tmp_path, _raw_parse(recipient_name="Jane", recipient_address="", address_evidence="", to="Jane"))
    result = agent.handle("email Jane that the audit call moved to 3pm")
    assert _sent(tmp_path) == [] and len(llm.calls) == 1
    assert "address" in result.answer.lower() and "Jane" in result.answer and result.parsed["kind"] == "missing_address"


def test_invented_address_for_a_bare_name_is_dropped_and_asks(tmp_path):
    agent, _ = _agent(tmp_path, _raw_parse(recipient_name="Jane", recipient_address="jane@example.com", address_evidence="Jane", to="jane@example.com"))
    result = agent.handle("email Jane that the call moved")
    assert _sent(tmp_path) == [] and "address" in result.answer.lower()


def test_address_with_evidence_not_in_the_request_is_dropped(tmp_path):
    agent, _ = _agent(tmp_path, _raw_parse(recipient_name="Jane", recipient_address="jane@example.com", address_evidence="her address is jane@example.com"))
    agent.handle("email Jane that the call moved")
    assert _sent(tmp_path) == []


def test_name_and_address_are_paired_when_the_request_gives_both(tmp_path):
    agent, _ = _agent(tmp_path, _raw_parse(recipient_name="Janet", recipient_address="jc@acme.com", address_evidence="jc@acme.com"))
    agent.handle("email Janet at jc@acme.com that the call moved")
    assert _sent(tmp_path)[0]["to"] == "jc@acme.com"


def test_bare_name_resolves_from_the_mailbox_first_turn(tmp_path):
    EmailStore(path=str(tmp_path / "emails.json")).create_email("inbox", "me@example.com", "lena.ortiz@example.com", "Badge", "x")
    agent, _ = _agent(tmp_path, _raw_parse(recipient_name="Lena", recipient_address="", to="Lena"))
    agent.handle("email Lena that the badge audit is done")
    assert _sent(tmp_path)[0]["to"] == "lena.ortiz@example.com"


def test_address_known_only_from_the_mailbox_is_accepted(tmp_path):
    EmailStore(path=str(tmp_path / "emails.json")).create_email("inbox", "me@example.com", "pat@example.com", "Hi", "x")
    agent, _ = _agent(tmp_path, _raw_parse(recipient_name="Pat", recipient_address="pat@example.com", address_evidence=""))
    agent.handle("email Pat that we are done")
    assert _sent(tmp_path)[0]["to"] == "pat@example.com"


def test_one_unresolved_name_among_two_recipients_asks(tmp_path):
    agent, _ = _agent(tmp_path, _raw_parse(recipient_name="Dana, Marcus", recipient_address="dana@example.com", address_evidence="dana@example.com"))
    result = agent.handle("email dana@example.com and Marcus that the audit is done")
    assert _sent(tmp_path) == [] and "Marcus" in result.answer


def test_two_verified_addresses_given_as_a_list_are_both_used(tmp_path):
    agent, _ = _agent(tmp_path, _raw_parse(recipient_address=["dana@example.com", "raj@example.com"], address_evidence="dana@example.com and raj@example.com"))
    agent.handle("email dana@example.com and raj@example.com about the SAR deadline")
    assert _sent(tmp_path)[0]["to"] == "dana@example.com, raj@example.com"


def test_older_reply_with_only_to_is_still_read(tmp_path):
    agent, _ = _agent(tmp_path, json.dumps({"intent": "send", "to": "dana@example.com", "subject": "S", "body": "Hello", "query": "", "folder": ""}))
    agent.handle("email dana@example.com hello")
    assert len(_sent(tmp_path)) == 1


def test_no_recipient_at_all_still_asks_who(tmp_path):
    agent, _ = _agent(tmp_path, _raw_parse(to="", recipient_name="", recipient_address=""))
    assert "Who should I send" in agent.handle("send an email about the audit").answer


def test_non_string_evidence_fields_never_raise(tmp_path):
    agent, _ = _agent(tmp_path, _raw_parse(draft_evidence=None, address_evidence=["x"], recipient_name=None, recipient_address={"a": 1}))
    assert agent.handle("email dana@example.com hi").answer


# --- #127: only the requested earlier result, a stated length, no subject leak ----

_TWO_RESULTS = (
    "email test.person@example.com the threshold, subject CTR limit" + _MARKER
    + "[compliance result]\nThe CTR threshold is $10,000 in cash. Banks file within 15 days. Aggregation applies.\n\n"
    + "[case result]\nOpened case #7 (high, BSA). Logged notification #3."
)


def _typed_send(body="Hi Test,\n\nThe CTR threshold is $10,000.\n\nBest regards", **extra):
    d = {"intent": "send", "to": "test.person@example.com", "subject": "CTR limit", "body": body, "query": "", "folder": "", **extra}
    return json.dumps(d)


def _sent127(store, reply, request, **kw):
    agent = EmailAgentGraph(llm=_FakeChatSummarizer(replies=[reply, "Sent."]), email_store=store)
    return agent.handle(request, **kw).result["sent_email"]["body"]


def test_only_the_chosen_result_is_the_body(store):
    reply = _typed_send(content_evidence="the threshold", content_sources=["compliance"], content_scope="whole")
    body = _sent127(store, reply, _TWO_RESULTS)
    assert "$10,000 in cash" in body
    assert "case #7" not in body and "notification" not in body.lower()


def test_part_scope_uses_the_models_own_body_not_the_result_dump(store):
    reply = _typed_send(content_evidence="the threshold", content_sources=["compliance"], content_scope="part")
    body = _sent127(store, reply, _TWO_RESULTS)
    assert "The CTR threshold is $10,000." in body
    assert "Aggregation" not in body and "case #7" not in body


def test_evidence_not_in_users_words_never_dumps_every_result(store):
    reply = _typed_send(content_evidence="send everything", content_sources=["compliance", "case"])
    body = _sent127(store, reply, _TWO_RESULTS)
    assert "Opened case #7" not in body and "Aggregation" not in body
    assert "The CTR threshold is $10,000." in body  # the model's own body


def test_unknown_label_with_one_result_keeps_that_result(store):
    req = "email test.person@example.com the summary" + _MARKER + "[compliance result]\nSAR is due in 30 days."
    reply = _typed_send(content_evidence="the summary", content_sources=["research"])
    assert "SAR is due in 30 days." in _sent127(store, reply, req)


def test_malformed_sources_field_does_not_crash_or_dump(store):
    reply = _typed_send(content_evidence="the threshold", content_sources="compliance")
    body = _sent127(store, reply, _TWO_RESULTS)
    assert "Opened case #7" not in body


def test_missing_sources_field_keeps_every_result(store):
    """An older parse (or another model) that never sends the field behaves as before (#38)."""
    assert "Opened case #7" in _sent127(store, _typed_send(), _TWO_RESULTS)


LONG = "A SAR is due in 30 days. If no suspect is known it is 60 days. Continuing activity needs review every 90 days. Keep copies five years."


def _long_req(extra=""):
    return "email test.person@example.com the deadline, 2 lines max, subject SAR" + _MARKER + "[compliance result]\n" + LONG + extra


def test_stated_line_limit_cuts_the_result(store):
    reply = _typed_send(content_evidence="the deadline", content_sources=["compliance"], length_evidence="2 lines max")
    body = _sent127(store, reply, _long_req())
    assert "30 days" in body and "60 days" in body
    assert "90 days" not in body and "five years" not in body


def test_line_limit_checks_the_users_original_words(store):
    req = "email test.person@example.com the deadline" + _MARKER + "[compliance result]\n" + LONG
    reply = _typed_send(content_evidence="the deadline", content_sources=["compliance"], length_evidence="2 lines max")
    assert "90 days" in _sent127(store, reply, req)  # quote is nowhere in the user's words: no limit
    assert "90 days" not in _sent127(store, reply, req, original_query="too long. 2 lines max. email it")


def test_length_words_without_a_number_set_no_limit(store):
    req = "email test.person@example.com the deadline, keep it short" + _MARKER + "[compliance result]\n" + LONG
    reply = _typed_send(content_evidence="the deadline", content_sources=["compliance"], length_evidence="keep it short")
    assert "90 days" in _sent127(store, reply, req)


def test_number_words_and_a_huge_number_in_the_limit(store):
    reply = _typed_send(content_evidence="the deadline", content_sources=["compliance"], length_evidence="two sentences")
    assert "90 days" not in _sent127(store, reply, _long_req().replace("2 lines max", "two sentences"))
    reply = _typed_send(content_evidence="the deadline", content_sources=["compliance"], length_evidence="50 lines")
    assert "90 days" in _sent127(store, reply, _long_req().replace("2 lines max", "50 lines"))


def test_line_limit_applies_to_the_models_body(store):
    body = "Hi Test,\n\nOne fact. Two facts. Three facts. Four facts.\n\nBest regards"
    reply = _typed_send(body=body, length_evidence="2 lines max")
    out = _sent127(store, reply, "email test.person@example.com the facts, 2 lines max, subject Facts")
    assert "Two facts" in out and "Three facts" not in out and out.startswith("Hi Test") and out.rstrip().endswith("Best regards")


def test_subject_instruction_does_not_leak_into_dictated_body(store):
    reply = _typed_send(subject="Sync Time", body="x")
    out = _sent127(store, reply, 'email test.person@example.com that the sync is at 9:30 tmrw, subject "Sync Time"')
    assert "9:30" in out and "ubject" not in out


def test_subject_instruction_does_not_leak_into_model_body(store):
    reply = _typed_send(subject="Sync Time", body='Hi Test,\n\nThe sync is at 9:30, subject Sync Time.\n\nBest regards')
    out = _sent127(store, reply, "email test.person@example.com the sync time")
    assert "ubject" not in out and "9:30" in out


def test_stated_total_that_disagrees_with_the_list_is_corrected(store):
    for i in range(9):
        store.create_email("sent", "test.person@example.com", "me@example.com", f"S{i}", "b")
    parse = json.dumps({"intent": "search", "to": "", "subject": "", "body": "", "query": "", "party": "test.person@example.com", "direction": "to", "folder": "sent"})
    agent = EmailAgentGraph(llm=_FakeChatSummarizer(replies=[parse, "Here they are. That makes 7 emails in total."]), email_store=store)
    answer = agent.handle("show me the emails i sent to test.person@example.com").answer
    assert "9 emails in total" in answer and "7 emails" not in answer


# --- long attached results get the larger parse cap (#127/#128) --------------

_ATTACHED = (
    "email sam@example.com the summary"
    "\n\nUse the following earlier result as the content this request refers to (do not copy):\n"
    "[compliance result]\nThe CTR threshold is $10,000 in currency.\n"
)


class _CapChatSummarizer(_FakeChatSummarizer):
    """A provider whose chat() accepts a per-call output cap, like AnthropicSummarizer."""

    def chat(self, system_prompt, user_message, max_tokens=None):
        self.calls.append({"system_prompt": system_prompt, "user_message": user_message, "max_tokens": max_tokens})
        return self.replies[min(len(self.calls) - 1, len(self.replies) - 1)]


def test_parse_with_attached_results_asks_for_the_larger_cap(tmp_path):
    from anthropic_llm import MAX_TOKENS_LONG_CONTEXT

    llm = _CapChatSummarizer(replies=[_parse_reply("send", to="sam@example.com"), "ok"])
    EmailAgentGraph(llm=llm, email_store=EmailStore(path=str(tmp_path / "e.json"))).handle(_ATTACHED)
    assert llm.calls[0]["max_tokens"] == MAX_TOKENS_LONG_CONTEXT


def test_parse_without_attached_results_keeps_the_default_cap(tmp_path):
    llm = _CapChatSummarizer(replies=[_parse_reply("send", to="sam@example.com"), "ok"])
    EmailAgentGraph(llm=llm, email_store=EmailStore(path=str(tmp_path / "e.json"))).handle("email sam@example.com hello")
    assert llm.calls[0]["max_tokens"] is None


def test_parse_with_attached_results_works_for_a_provider_without_a_cap_argument(tmp_path):
    llm = _FakeChatSummarizer(replies=[_parse_reply("send", to="sam@example.com"), "ok"])
    result = EmailAgentGraph(llm=llm, email_store=EmailStore(path=str(tmp_path / "e.json"))).handle(_ATTACHED)
    assert result.parsed["intent"] == "send"


def test_synthesis_prompt_says_a_sent_email_was_sent_and_never_claims_non_delivery():
    from email_prompts import EMAIL_SYNTHESIS_SYSTEM_PROMPT as P

    assert "WAS sent" in P
    assert "nothing is actually delivered" not in P.replace("\n", " ")


# GitHub #127: a "that" inside the planner's paraphrase is not a dictated message; the cut-off clause must not
# become the whole body.
_PARAPHRASE_TASK = (
    'email sam@example.com with subject "FDA audit trail" a 2 lines max summary of the audit trail answer: '
    "systems that create, modify, or delete electronic records must keep time-stamped audit trails (21 CFR 11.10(e))"
)


def test_clause_after_a_relative_that_is_not_used_as_the_body():
    from email_agent import _grounded_body

    parsed = {"supplied_content": "a 2 lines max summary of the audit trail answer"}
    body = _grounded_body("Hi Sam,\n\nTime-stamped audit trails are required.\n\nBest regards", "sam@example.com",
                          _PARAPHRASE_TASK, parsed["supplied_content"], "FDA audit trail", parsed)
    assert "Time-stamped audit trails are required." in body
    assert "delete electronic records" not in body


def test_dictated_clause_is_still_used_verbatim():
    from email_agent import _grounded_body

    body = _grounded_body("Hi Jane,\n\nPadded paraphrase.", "jane@example.com",
                          "email jane@example.com that the call moved to 3pm", "that the call moved to 3pm", "Call", {})
    assert "The call moved to 3pm." in body and "Padded" not in body


def test_attached_result_with_unverifiable_choice_keeps_the_models_body_not_a_bare_followup():
    from email_agent import _grounded_body

    request = ("email sam@example.com an audit trail summary\n\nUse the following earlier result as the content this request "
               "refers to (do not invent other content):\n[earlier result]\nAudit trails are required.\n\n[calendar result]\nBooked.")
    body = _grounded_body("Hi Sam,\n\nAudit trails are required.\n\nBest regards", "sam@example.com", request, "none", "Audit", {})
    assert "Audit trails are required." in body and "follow up" not in body


def test_longer_supplied_quote_ending_in_a_that_clause_is_not_the_dictated_message():
    from email_agent import _dictated, _stated_content

    task = "email sam a summary of the rule: audit trails that independently record the date and time of entries"
    assert not _dictated(_stated_content(task), "a summary of the rule: audit trails that independently record the date and time of entries")
    assert _dictated(_stated_content("email jane that the call moved to 3pm"), "that the call moved to 3pm")


_LONE_CALENDAR = ("send the shortened audit trail summary to sam@example.com\n\nUse the following earlier result as the content this "
                  "request refers to (do not invent other content):\n[calendar result]\nI've added a Reminder for tomorrow at 9:00.")


def test_lone_calendar_result_is_not_the_body_when_the_parse_names_no_content():
    from email_agent import _grounded_body

    parsed = {"content_sources": [], "content_evidence": ""}
    body = _grounded_body("Hi Sam,\n\nAudit trails must be time-stamped.\n\nBest regards", "sam@example.com", _LONE_CALENDAR, "none", "Audit", parsed)
    assert "Audit trails must be time-stamped." in body and "Reminder" not in body


def test_lone_calendar_result_chosen_and_quoted_by_the_user_is_still_the_body():
    from email_agent import _grounded_body

    parsed = {"content_sources": ["calendar"], "content_evidence": "the shortened audit trail summary"}
    body = _grounded_body("Hi Sam,\n\nx", "sam@example.com", _LONE_CALENDAR, "none", "Audit", parsed,
                          original_query="email the shortened audit trail summary to sam")
    assert "Reminder" in body


def test_lone_compliance_result_is_still_the_body_when_the_choice_is_unverifiable():
    from email_agent import _selected_results

    labeled = [("compliance", "Audit trails are required.")]
    assert _selected_results(labeled, {"content_sources": [], "content_evidence": ""}, "send it") == (["Audit trails are required."], False)


def test_max_lines_reads_a_plain_cap_when_the_parse_left_length_evidence_empty():
    from email_agent import _max_lines

    assert _max_lines({"length_evidence": ""}, "shorter please, 2 lines max, send it to sam") == 2
    assert _max_lines({}, "email sam a summary, keep it to three sentences") == 3
    assert _max_lines({"length_evidence": "2-line"}, "send the 2-line summary") == 2
    assert _max_lines({}, "open a case with 2 lines of notes") == 0
    assert _max_lines({}, "summarize it") == 0
