"""Full-graph integration tests for CalendarAgentGraph with a fake LLM
and a real CalendarStore on a tmp_path file (no network calls, no AWS
cost, never the real data/calendar_events.json) — tests the graph's
PLUMBING (intent routing, free-vs-conflict booking branch, propose-
alternatives, parse-failure/synthesize-failure fallbacks), not real NL
understanding. Mirrors test_research_agent.py/test_orchestrator_agent.py's
pattern.
"""
import json

import pytest

from calendar_agent import CalendarAgentGraph, _default_llm, resolve_date_phrase
from calendar_store import CalendarStore

TODAY = "2026-11-30"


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


def _parse_reply(intent, date_phrase=TODAY, start_time="14:00", duration_minutes=30, title="Meeting with Jane", attendees=None, end_time=""):
    return json.dumps({
        "end_time": end_time,
        "intent": intent,
        "date_phrase": date_phrase,
        "start_time": start_time,
        "duration_minutes": duration_minutes,
        "title": title,
        "attendees": attendees or ["jane@example.com"],
    })


@pytest.fixture
def store(tmp_path):
    return CalendarStore(tmp_path / "events.json")


# --- Schedule: free slot -----------------------------------------------


def test_schedule_free_slot_books_event(store):
    fake_llm = _FakeChatSummarizer(replies=[_parse_reply("schedule"), "Booked it for you."])
    agent = CalendarAgentGraph(llm=fake_llm, calendar_store=store)

    result = agent.handle("book a 30 minute meeting with Jane next Tuesday at 2pm", today=TODAY)

    assert result.result["booked_event"]["title"] == "Meeting with Jane"
    assert store.list_events(TODAY)[0]["title"] == "Meeting with Jane"
    assert result.answer == "Booked it for you."
    assert any("CalendarVerifier" in line for line in result.trace)


# --- e2e-found bugs: list-vs-availability, missing time, bad range -------


def test_whats_on_my_calendar_is_listed_even_if_llm_says_check_availability(store):
    store.create_event("2026-12-03", "14:00", "15:30", "Board prep")
    fake_llm = _FakeChatSummarizer(replies=[_parse_reply("check_availability", date_phrase="2026-12-03", start_time=""), "ok"])
    r = CalendarAgentGraph(llm=fake_llm, calendar_store=store).handle("what's on my calendar on 2026-12-03?", today=TODAY)
    assert [e["title"] for e in r.result["events"]] == ["Board prep"]


def test_am_i_free_without_time_stays_an_availability_check(store):
    fake_llm = _FakeChatSummarizer(replies=[_parse_reply("check_availability", start_time=""), "ok"])
    r = CalendarAgentGraph(llm=fake_llm, calendar_store=store).handle("am I free today?", today=TODAY)
    assert "events" not in r.result and "suggested_slots" in r.result


def test_schedule_without_start_time_books_nothing_and_asks_for_it(store):
    fake_llm = _FakeChatSummarizer(replies=[_parse_reply("schedule", start_time="")])
    r = CalendarAgentGraph(llm=fake_llm, calendar_store=store).handle("book a meeting with Jane", today=TODAY)
    assert "start time" in r.answer
    assert store.list_events(TODAY) == []
    assert len(fake_llm.calls) == 1  # no synthesize call


def test_schedule_with_garbage_start_time_is_treated_as_missing(store):
    fake_llm = _FakeChatSummarizer(replies=[_parse_reply("schedule", start_time="soon")])
    r = CalendarAgentGraph(llm=fake_llm, calendar_store=store).handle("book a meeting", today=TODAY)
    assert "start time" in r.answer and store.list_events(TODAY) == []


@pytest.mark.parametrize("end", ["16:00", "17:00"])
def test_end_before_or_equal_start_books_nothing_and_explains(store, end):
    fake_llm = _FakeChatSummarizer(replies=[_parse_reply("schedule", start_time="17:00", end_time=end)])
    r = CalendarAgentGraph(llm=fake_llm, calendar_store=store).handle("book 5pm to 4pm", today=TODAY)
    assert "not after start" in r.answer and "didn't book" in r.answer
    assert store.list_events(TODAY) == []


def test_explicit_end_time_sets_duration(store):
    fake_llm = _FakeChatSummarizer(replies=[_parse_reply("schedule", start_time="16:00", end_time="17:30"), "ok"])
    r = CalendarAgentGraph(llm=fake_llm, calendar_store=store).handle("book 4pm to 5:30pm", today=TODAY)
    assert r.result["booked_event"]["end_time"] == "17:30"


# --- Schedule: conflict --------------------------------------------------


def test_schedule_conflict_proposes_alternatives_without_booking(store):
    store.create_event(TODAY, "14:00", "14:30", "Existing meeting")
    fake_llm = _FakeChatSummarizer(replies=[_parse_reply("schedule"), "That time's taken; here are alternatives."])
    agent = CalendarAgentGraph(llm=fake_llm, calendar_store=store)

    result = agent.handle("book a 30 minute meeting with Jane today at 2pm", today=TODAY)

    assert "booked_event" not in result.result
    assert result.result["suggested_slots"]
    # Only the original event remains — nothing new was booked.
    assert len(store.list_events(TODAY)) == 1
    assert any("proposed alternatives" in line for line in result.trace)


# --- Check availability --------------------------------------------------


def test_check_availability_free_does_not_book(store):
    fake_llm = _FakeChatSummarizer(replies=[_parse_reply("check_availability"), "You're free then."])
    agent = CalendarAgentGraph(llm=fake_llm, calendar_store=store)

    result = agent.handle("am I free today at 2pm", today=TODAY)

    assert result.result["free"] is True
    assert store.list_events(TODAY) == []


def test_check_availability_conflict_suggests_alternatives(store):
    store.create_event(TODAY, "14:00", "14:30", "Existing meeting")
    fake_llm = _FakeChatSummarizer(replies=[_parse_reply("check_availability"), "You're busy then; try later."])
    agent = CalendarAgentGraph(llm=fake_llm, calendar_store=store)

    result = agent.handle("am I free today at 2pm", today=TODAY)

    assert result.result["free"] is False
    assert result.result["suggested_slots"]


def test_check_availability_without_specific_time_lists_free_slots(store):
    fake_llm = _FakeChatSummarizer(replies=[
        _parse_reply("check_availability", start_time=""), "Here's your free time today.",
    ])
    agent = CalendarAgentGraph(llm=fake_llm, calendar_store=store)

    result = agent.handle("am I free today", today=TODAY)

    assert "suggested_slots" in result.result
    assert "start_time" not in result.result


# --- List events -----------------------------------------------------------


def test_list_events_returns_stored_events(store):
    store.create_event(TODAY, "09:00", "09:30", "Standup")
    fake_llm = _FakeChatSummarizer(replies=[_parse_reply("list_events"), "You have a Standup at 9am."])
    agent = CalendarAgentGraph(llm=fake_llm, calendar_store=store)

    result = agent.handle("what's on my calendar today", today=TODAY)

    assert result.result["events"][0]["title"] == "Standup"
    assert len(fake_llm.calls) == 2


# --- Parse failure ----------------------------------------------------------


def test_parse_failure_on_llm_unavailable_uses_static_fallback(store):
    from bedrock_llm import BedrockUnavailable

    fake_llm = _FailingChatSummarizer(exc=BedrockUnavailable("simulated provider outage"))
    agent = CalendarAgentGraph(llm=fake_llm, calendar_store=store)

    result = agent.handle("book something", today=TODAY)

    assert "couldn't understand" in result.answer
    assert len(fake_llm.calls) == 1  # never reached synthesize
    assert any("parse failed" in line for line in result.trace)


def test_parse_failure_on_malformed_json_uses_static_fallback(store):
    fake_llm = _FakeChatSummarizer(replies=["not json at all"])
    agent = CalendarAgentGraph(llm=fake_llm, calendar_store=store)

    result = agent.handle("book something", today=TODAY)

    assert "couldn't understand" in result.answer


def test_parse_failure_on_unknown_intent_uses_static_fallback(store):
    fake_llm = _FakeChatSummarizer(replies=[json.dumps({"intent": "delete_everything", "date_phrase": TODAY})])
    agent = CalendarAgentGraph(llm=fake_llm, calendar_store=store)

    result = agent.handle("do something weird", today=TODAY)

    assert "couldn't understand" in result.answer


# --- Past dates ----------------------------------------------------------
# A real gap found by manual testing: nothing stopped "schedule" from
# silently booking a meeting in the past. check_availability/list_events
# for a past date are legitimate ("was I free yesterday") and must stay
# allowed — only "schedule" is rejected.


def test_schedule_rejects_an_explicit_past_date(store):
    fake_llm = _FakeChatSummarizer(replies=[_parse_reply("schedule", date_phrase="2020-01-01")])
    agent = CalendarAgentGraph(llm=fake_llm, calendar_store=store)

    result = agent.handle("book a meeting on 2020-01-01 at 2pm", today=TODAY)

    assert "can't schedule a meeting in the past" in result.answer
    assert "past" in result.parsed["error"]
    assert store.list_events("2020-01-01") == []


def test_schedule_rejects_yesterday(store):
    fake_llm = _FakeChatSummarizer(replies=[_parse_reply("schedule", date_phrase="yesterday")])
    agent = CalendarAgentGraph(llm=fake_llm, calendar_store=store)

    result = agent.handle("book a meeting yesterday at 2pm", today=TODAY)

    assert "past" in result.parsed["error"]


def test_schedule_for_today_is_not_rejected(store):
    fake_llm = _FakeChatSummarizer(replies=[_parse_reply("schedule", date_phrase="today"), "Booked."])
    agent = CalendarAgentGraph(llm=fake_llm, calendar_store=store)

    result = agent.handle("book a meeting today at 2pm", today=TODAY)

    assert result.result["booked_event"]["date"] == TODAY


def test_check_availability_for_a_past_date_is_allowed(store):
    store.create_event("2026-11-29", "14:00", "14:30", "Old meeting")
    fake_llm = _FakeChatSummarizer(replies=[_parse_reply("check_availability", date_phrase="yesterday"), "You were busy."])
    agent = CalendarAgentGraph(llm=fake_llm, calendar_store=store)

    result = agent.handle("was I free yesterday at 2pm", today=TODAY)

    assert result.result["date"] == "2026-11-29"
    assert result.result["free"] is False


def test_list_events_for_a_past_date_is_allowed(store):
    store.create_event("2026-11-29", "09:00", "09:30", "Old standup")
    fake_llm = _FakeChatSummarizer(replies=[_parse_reply("list_events", date_phrase="yesterday"), "You had a standup."])
    agent = CalendarAgentGraph(llm=fake_llm, calendar_store=store)

    result = agent.handle("what was on my calendar yesterday", today=TODAY)

    assert result.result["events"][0]["title"] == "Old standup"


def test_none_intent_and_hidden_raw_error_calendar(store):
    # Regression: the parse prompt offers "none" for non-requests (a
    # mis-parsed "!!!" used to be guessed into a real intent), it must land
    # on the friendly static reply, and the raw parse error (which embeds
    # the parsed dict) must be in the trace only, never the answer.
    fake_llm = _FakeChatSummarizer(replies=[json.dumps({"intent": "none"})])
    agent = CalendarAgentGraph(llm=fake_llm, calendar_store=store)

    result = agent.handle("!!!", today=TODAY)

    assert "couldn't understand" in result.answer
    assert "reason" not in result.answer and "{" not in result.answer
    assert any("parse error (" in line and "none" in line for line in result.trace)
    assert len(fake_llm.calls) == 1  # never reached synthesize
    assert '"none"' in fake_llm.calls[0]["system_prompt"]


# --- Synthesize failure ------------------------------------------------------


def test_synthesize_llm_failure_falls_back_to_template_with_booked_event(store):
    from groq_llm import GroqUnavailable

    class _FirstOkThenFailing:
        model_id = "fake-test-model"

        def __init__(self):
            self.calls = []

        def chat(self, system_prompt, user_message):
            self.calls.append(user_message)
            if len(self.calls) == 1:
                return _parse_reply("schedule")
            raise GroqUnavailable("simulated outage")

    agent = CalendarAgentGraph(llm=_FirstOkThenFailing(), calendar_store=store)

    result = agent.handle("book a 30 minute meeting with Jane today at 2pm", today=TODAY)

    assert "Booked 'Meeting with Jane'" in result.answer
    assert "Local demo calendar" in result.answer
    assert any("LLM unavailable" in line for line in result.trace)


# --- Store failure -----------------------------------------------------------
# A real gap found by manual testing: unlike an LLM failure (which every
# node already degrades gracefully from), nothing caught a failure from
# CalendarStore itself (a corrupted data/calendar_events.json, or a write
# that can't be persisted) — it crashed .handle() with a raw, unhandled
# exception. check_availability_node/book_event_node/list_events_node/
# propose_alternatives_node now catch StoreUnavailable and route to
# store_error_node instead, same "don't let a broken step guess further
# downstream, no further LLM call" principle as parse_error_node.


def test_check_availability_store_read_failure_falls_back_to_static_answer(tmp_path):
    store_path = tmp_path / "events.json"
    store_path.write_text("{not valid json!!!")  # simulates a corrupted store file
    store = CalendarStore(store_path)
    fake_llm = _FakeChatSummarizer(replies=[_parse_reply("check_availability")])
    agent = CalendarAgentGraph(llm=fake_llm, calendar_store=store)

    result = agent.handle("am I free today at 2pm", today=TODAY)

    assert "couldn't reach the local calendar store" in result.answer
    assert len(fake_llm.calls) == 1  # never reached synthesize
    assert any("calendar store unavailable" in line for line in result.trace)


def test_list_events_store_read_failure_falls_back_to_static_answer(tmp_path):
    store_path = tmp_path / "events.json"
    store_path.write_text("{not valid json!!!")
    store = CalendarStore(store_path)
    fake_llm = _FakeChatSummarizer(replies=[_parse_reply("list_events")])
    agent = CalendarAgentGraph(llm=fake_llm, calendar_store=store)

    result = agent.handle("what's on my calendar today", today=TODAY)

    assert "couldn't reach the local calendar store" in result.answer


def test_book_event_store_write_failure_falls_back_to_static_answer(store, monkeypatch):
    def _broken_create_event(*args, **kwargs):
        raise OSError("simulated disk-full error on write")

    monkeypatch.setattr(store, "create_event", _broken_create_event)
    fake_llm = _FakeChatSummarizer(replies=[_parse_reply("schedule")])
    agent = CalendarAgentGraph(llm=fake_llm, calendar_store=store)

    result = agent.handle("book a meeting today at 2pm", today=TODAY)

    assert "couldn't reach the local calendar store" in result.answer
    assert store.list_events(TODAY) == []  # nothing persisted


def test_propose_alternatives_store_failure_falls_back_to_static_answer(store, monkeypatch):
    store.create_event(TODAY, "14:00", "14:30", "Existing meeting")

    def _broken_suggest_slots(*args, **kwargs):
        raise OSError("simulated disk-full error on read")

    monkeypatch.setattr(store, "suggest_slots", _broken_suggest_slots)
    fake_llm = _FakeChatSummarizer(replies=[_parse_reply("schedule")])
    agent = CalendarAgentGraph(llm=fake_llm, calendar_store=store)

    result = agent.handle("book a meeting today at 2pm", today=TODAY)

    assert "couldn't reach the local calendar store" in result.answer


# --- resolve_date_phrase (deterministic date resolution, not left to the LLM) ---
# TODAY = "2026-11-30", a Monday — regression coverage for the real,
# observed bug this replaced: the LLM resolving "next Tuesday" to a
# date that wasn't even a Tuesday.


def test_resolve_date_phrase_today_and_tomorrow():
    assert resolve_date_phrase("today", TODAY) == "2026-11-30"
    assert resolve_date_phrase("tomorrow", TODAY) == "2026-12-01"
    assert resolve_date_phrase("yesterday", TODAY) == "2026-11-29"


def test_resolve_date_phrase_bare_weekday_is_the_nearest_upcoming_one():
    # Today is Monday; plain "tuesday" is tomorrow, "sunday" is 6 days out.
    assert resolve_date_phrase("tuesday", TODAY) == "2026-12-01"
    assert resolve_date_phrase("sunday", TODAY) == "2026-12-06"


def test_resolve_date_phrase_next_this_coming_weekday_qualifiers():
    assert resolve_date_phrase("next tuesday", TODAY) == "2026-12-01"
    assert resolve_date_phrase("this tuesday", TODAY) == "2026-12-01"
    assert resolve_date_phrase("coming tuesday", TODAY) == "2026-12-01"


def test_resolve_date_phrase_weekday_same_as_today_resolves_a_week_out():
    # Today itself is Monday — a bare "monday" must mean next week's
    # Monday, never today (strictly-after-today is the whole point).
    assert resolve_date_phrase("monday", TODAY) == "2026-12-07"


def test_resolve_date_phrase_iso_date_passes_through():
    assert resolve_date_phrase("2026-12-25", TODAY) == "2026-12-25"


def test_resolve_date_phrase_is_case_and_whitespace_insensitive():
    assert resolve_date_phrase("  Next Tuesday  ", TODAY) == "2026-12-01"


def test_resolve_date_phrase_unsupported_phrase_raises_value_error():
    with pytest.raises(ValueError):
        resolve_date_phrase("in 3 days", TODAY)


def test_resolve_date_phrase_empty_phrase_raises_value_error():
    with pytest.raises(ValueError):
        resolve_date_phrase("", TODAY)


def test_schedule_with_next_tuesday_phrase_resolves_via_code_not_the_llm(store):
    # End-to-end: the fake LLM returns the literal phrase "next tuesday"
    # (what the real prompt now asks for), never an actual date — this
    # fails unless parse_request_node resolves it itself.
    fake_llm = _FakeChatSummarizer(replies=[_parse_reply("schedule", date_phrase="next tuesday"), "Booked."])
    agent = CalendarAgentGraph(llm=fake_llm, calendar_store=store)

    result = agent.handle("book a meeting with Jane next Tuesday at 2pm", today=TODAY)

    assert result.parsed["date"] == "2026-12-01"
    assert result.result["booked_event"]["date"] == "2026-12-01"


# --- Provider selection (mirrors test_research_agent.py's _default_llm coverage) ---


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
# this confirms CalendarAgentGraph actually uses it.


def test_handle_passes_langfuse_callback_when_configured(monkeypatch, fake_langfuse, store):
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk-test")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk-test")

    agent = CalendarAgentGraph(llm=_FakeChatSummarizer(), calendar_store=store)
    assert isinstance(agent.langfuse_handler, fake_langfuse.handler_cls)

    captured = {}

    def _fake_invoke(state, config=None):
        captured["config"] = config
        return {"answer": "the final answer", "trace": []}

    agent.app.invoke = _fake_invoke
    agent.handle("book something", today=TODAY)
    assert captured["config"] == {"callbacks": [agent.langfuse_handler]}
    assert fake_langfuse.calls == [
        {"type": "propagate_attributes", "trace_name": "CalendarAgentGraph", "tags": ["calendar"]},
        {
            "type": "span_open",
            "as_type": "span",
            "name": "CalendarAgentGraph",
            "input": {"request": "book something", "today": TODAY},
            "model": None,
        },
        {"type": "span_update", "output": {"answer": "the final answer"}, "usage_details": None},
    ]


# --- Issue #32: unsupported cancel/reschedule, abbreviations, multi-day, topic ---

WED = "2026-12-02"


@pytest.mark.parametrize("request_text", [
    "actually cancel the Jane meeting tomorrow, she's out",
    "reschedule the SAR review with Jane Cooper from tomorrow 2pm to Friday 2pm",
    "move my 3pm call to Thursday",
    "please postpone the standup",
])
def test_cancel_or_reschedule_gets_honest_unsupported_message_without_llm(store, request_text):
    fake_llm = _FakeChatSummarizer()
    result = CalendarAgentGraph(llm=fake_llm, calendar_store=store).handle(request_text, today=WED)

    assert fake_llm.calls == []
    assert "can't cancel, reschedule" in result.answer
    assert "rephrase" not in result.answer
    assert result.status == "failed"
    assert store.list_events("2026-12-03") == []


def test_llm_modify_intent_is_also_unsupported(store):
    fake_llm = _FakeChatSummarizer(replies=[_parse_reply("modify", date_phrase="tomorrow")])
    result = CalendarAgentGraph(llm=fake_llm, calendar_store=store).handle("scrap that thing", today=WED)
    assert "can't cancel, reschedule" in result.answer


def test_booking_request_with_normal_words_is_not_flagged_unsupported(store):
    fake_llm = _FakeChatSummarizer(replies=[_parse_reply("schedule", date_phrase="tomorrow"), "ok"])
    result = CalendarAgentGraph(llm=fake_llm, calendar_store=store).handle("book a call with Mark tomorrow at 2pm", today=WED)
    assert "booked_event" in result.result


@pytest.mark.parametrize("phrase,expected", [
    ("tmrw", "2026-12-03"), ("tmr", "2026-12-03"), ("2morrow", "2026-12-03"),
    ("tonight", "2026-12-02"), ("thurs", "2026-12-03"), ("next fri", "2026-12-04"),
])
def test_resolve_date_phrases_abbreviations(phrase, expected):
    from calendar_agent import resolve_date_phrases
    assert resolve_date_phrases(phrase, WED) == [expected]


def test_resolve_date_phrases_lists_and_dedupes():
    from calendar_agent import resolve_date_phrases
    assert resolve_date_phrases("thursday and friday", WED) == ["2026-12-03", "2026-12-04"]
    assert resolve_date_phrases("mon, wed & mon", WED) == ["2026-12-07", "2026-12-09"]
    with pytest.raises(ValueError):
        resolve_date_phrases("thursday and someday", WED)


def test_tmrw_booking_end_to_end(store):
    fake_llm = _FakeChatSummarizer(replies=[_parse_reply("schedule", date_phrase="tmrw", start_time="14:15", duration_minutes=60), "ok"])
    result = CalendarAgentGraph(llm=fake_llm, calendar_store=store).handle("put a call with Mark from Legal tmrw 2:15pm, 1 hr", today=WED)
    assert result.result["booked_event"]["date"] == "2026-12-03"
    assert result.result["booked_event"]["end_time"] == "15:15"


def test_list_events_across_two_weekdays(store):
    store.create_event("2026-12-03", "10:00", "10:30", "Standup")
    fake_llm = _FakeChatSummarizer(replies=[_parse_reply("list_events", date_phrase="thursday and friday", start_time=""), "ok"])
    result = CalendarAgentGraph(llm=fake_llm, calendar_store=store).handle("what do i have on my calendar thursday and friday?", today=WED)
    assert [d["date"] for d in result.result["days"]] == ["2026-12-03", "2026-12-04"]
    assert len(result.result["days"][0]["events"]) == 1


def test_list_events_multi_day_template_fallback(store):
    from bedrock_llm import BedrockUnavailable

    class _Flaky(_FakeChatSummarizer):
        def chat(self, s, u):
            if self._call_index == 0:
                return super().chat(s, u)
            raise BedrockUnavailable("down")

    store.create_event("2026-12-03", "10:00", "10:30", "Standup")
    flaky = _Flaky(replies=[_parse_reply("list_events", date_phrase="thursday and friday", start_time="")])
    result = CalendarAgentGraph(llm=flaky, calendar_store=store).handle("thursday and friday?", today=WED)
    assert "Standup" in result.answer and "No events found on 2026-12-04" in result.answer


def test_list_events_multi_day_store_failure_falls_back(tmp_path):
    bad = tmp_path / "events.json"
    store = CalendarStore(bad)
    bad.write_text("not json")
    fake_llm = _FakeChatSummarizer(replies=[_parse_reply("list_events", date_phrase="thursday and friday", start_time="")])
    result = CalendarAgentGraph(llm=fake_llm, calendar_store=store).handle("thursday and friday?", today=WED)
    assert "couldn't reach the local calendar store" in result.answer


def test_multi_day_schedule_is_not_booked(store):
    fake_llm = _FakeChatSummarizer(replies=[_parse_reply("schedule", date_phrase="thursday and friday")])
    result = CalendarAgentGraph(llm=fake_llm, calendar_store=store).handle("book Jane thursday and friday 2pm", today=WED)
    assert "one day at a time" in result.answer
    assert store.list_events("2026-12-03") == []


@pytest.mark.parametrize("request_text,title,expected", [
    ("book a 30 min meeting w/ Jane Cooper tomorrow at 2pm about the SAR review", "Meeting with Jane Cooper", "Meeting with Jane Cooper: SAR review"),
    ("meet Jane about Q3 numbers tomorrow 2pm", "Meeting with Jane", "Meeting with Jane: Q3 numbers"),
    ("meet Jane tomorrow at 2pm", "Meeting with Jane", "Meeting with Jane"),
    ("meet Jane about the SAR review", "SAR review with Jane", "SAR review with Jane"),
])
def test_topic_is_kept_in_title(store, request_text, title, expected):
    fake_llm = _FakeChatSummarizer(replies=[_parse_reply("schedule", date_phrase="tomorrow", title=title), "ok"])
    result = CalendarAgentGraph(llm=fake_llm, calendar_store=store).handle(request_text, today=WED)
    assert result.result["booked_event"]["title"] == expected


# --- Issue #46: weekday + month/day phrases ---------------------------------

TODAY_DEC = "2026-12-02"  # a Wednesday


@pytest.mark.parametrize(
    "phrase",
    ["monday december 7", "Monday, December 7", "monday dec 7th", "mon dec 7", "december 7", "7 december", "the 7th of december", "dec. 7", "monday december 7 2026"],
)
def test_resolve_date_phrase_month_day_forms(phrase):
    assert resolve_date_phrase(phrase, TODAY_DEC) == "2026-12-07"


def test_resolve_date_phrase_month_day_weekday_mismatch_raises():
    with pytest.raises(ValueError):
        resolve_date_phrase("tuesday december 7", TODAY_DEC)


def test_resolve_date_phrase_invalid_month_day_raises():
    with pytest.raises(ValueError):
        resolve_date_phrase("february 30", TODAY_DEC)


def test_resolve_date_phrase_month_day_far_past_rolls_to_next_year():
    assert resolve_date_phrase("january 5", TODAY_DEC) == "2027-01-05"
    assert resolve_date_phrase("december 1", TODAY_DEC) == "2026-12-01"  # recent past stays


def test_resolve_date_phrases_comma_in_weekday_month_day_is_not_a_list():
    from calendar_agent import resolve_date_phrases

    assert resolve_date_phrases("monday, december 7", TODAY_DEC) == ["2026-12-07"]
    assert resolve_date_phrases("december 7 and december 8", TODAY_DEC) == ["2026-12-07", "2026-12-08"]


def test_issue_46_monday_december_7_books_instead_of_parse_error(store):
    fake = _FakeChatSummarizer(replies=[
        _parse_reply("schedule", date_phrase="monday december 7", start_time="11:00", duration_minutes=60,
                     title="Compliance Review", attendees=["Mr. Patel"]),
        "Booked.",
    ])
    agent = CalendarAgentGraph(llm=fake, calendar_store=store)
    result = agent.handle("Yes, Monday December 7 at 11:00 for 1 hour with Mr. Patel, titled Compliance Review please.", today=TODAY_DEC)
    assert result.result["booked_event"]["date"] == "2026-12-07"
    assert result.result["booked_event"]["start_time"] == "11:00"
    assert result.result["booked_event"]["end_time"] == "12:00"


def test_issue_46_mismatched_weekday_gets_parse_error_and_books_nothing(store):
    fake = _FakeChatSummarizer(replies=[_parse_reply("schedule", date_phrase="tuesday december 7", start_time="11:00")])
    agent = CalendarAgentGraph(llm=fake, calendar_store=store)
    result = agent.handle("book tuesday december 7 at 11", today=TODAY_DEC)
    assert "couldn't understand" in result.answer
    assert store.list_events("2026-12-07") == []


# --- Issue #47: durations, conditional booking, pronoun titles --------------


@pytest.mark.parametrize(
    "text,expected",
    [
        ("book 30 min w/ Jane tmrw 3pm", 30),
        ("a 30-minute meeting", 30),
        ("schedule a one hour review", 60),
        ("for 1 hour", 60),
        ("1.5 hours", 90),
        ("half an hour", 30),
        ("for 2 hrs", 120),
        ("no duration here", None),
        ("30 minutes or maybe 1 hour", None),
    ],
)
def test_extract_duration_minutes(text, expected):
    from calendar_agent import extract_duration_minutes

    assert extract_duration_minutes(text) == expected


def test_issue_47_stated_30_min_overrides_llm_60(store):
    fake = _FakeChatSummarizer(replies=[
        _parse_reply("schedule", date_phrase="tomorrow", start_time="15:00", duration_minutes=60,
                     title="meeting to review it with Jane", attendees=["Jane"]),
        "Booked.",
    ])
    agent = CalendarAgentGraph(llm=fake, calendar_store=store)
    result = agent.handle("ok. escalate case 8 to the compliance officer and book 30 min w/ Jane tmrw 3pm to review it", today=TODAY_DEC)
    ev = result.result["booked_event"]
    assert (ev["start_time"], ev["end_time"]) == ("15:00", "15:30")
    assert "case 8" in ev["title"] and " it " not in f" {ev['title']} "


def test_issue_47_pronoun_title_without_case_becomes_generic(store):
    from calendar_agent import _fix_pronoun_title

    assert _fix_pronoun_title("meeting to review it with Jane", "book 30 min with Jane", ["Jane"]) == "Meeting with Jane"
    assert _fix_pronoun_title("Sync", "x", []) == "Sync"
    assert _fix_pronoun_title("review it", "x", []) == "Meeting"


def test_issue_47_one_hour_availability_check_uses_60_minutes(store):
    fake = _FakeChatSummarizer(replies=[
        _parse_reply("check_availability", date_phrase="next monday", start_time="11:00", duration_minutes=0), "Free.",
    ])
    agent = CalendarAgentGraph(llm=fake, calendar_store=store)
    result = agent.handle("am I available next Monday at 11am for one hour?", today=TODAY_DEC)
    assert (result.result["start_time"], result.result["end_time"]) == ("11:00", "12:00")


def test_issue_47_check_then_book_conditional_books_when_free(store):
    fake = _FakeChatSummarizer(replies=[
        _parse_reply("check_availability", date_phrase="next monday", start_time="11:00", duration_minutes=30,
                     title="", attendees=["Mr. Patel"]),
        "Booked.",
    ])
    agent = CalendarAgentGraph(llm=fake, calendar_store=store)
    result = agent.handle(
        "Could you kindly check whether I am available next Monday at 11am, and if so please schedule a one hour review with Mr. Patel?",
        today=TODAY_DEC,
    )
    ev = result.result["booked_event"]
    assert (ev["date"], ev["start_time"], ev["end_time"]) == ("2026-12-07", "11:00", "12:00")


def test_issue_47_check_then_book_conditional_does_not_book_when_busy(store):
    store.create_event("2026-12-07", "11:30", "12:00", "Existing", [])
    fake = _FakeChatSummarizer(replies=[
        _parse_reply("check_availability", date_phrase="next monday", start_time="11:00"), "Busy.",
    ])
    agent = CalendarAgentGraph(llm=fake, calendar_store=store)
    result = agent.handle("check if I'm free next Monday at 11am and if so book a one hour review", today=TODAY_DEC)
    assert "booked_event" not in result.result
    assert len(store.list_events("2026-12-07")) == 1


def test_plain_availability_check_is_not_upgraded_to_booking(store):
    fake = _FakeChatSummarizer(replies=[_parse_reply("check_availability", date_phrase="tomorrow", start_time="15:00"), "Free."])
    agent = CalendarAgentGraph(llm=fake, calendar_store=store)
    result = agent.handle("am I free tomorrow at 3pm?", today=TODAY_DEC)
    assert "booked_event" not in result.result
    assert store.list_events("2026-12-03") == []


# --- Issue #47: stated duration beats a model-invented end_time ------------


def _booked(store, request_text, **reply_kwargs):
    fake_llm = _FakeChatSummarizer(replies=[_parse_reply("schedule", date_phrase="tmrw", **reply_kwargs), "ok"])
    r = CalendarAgentGraph(llm=fake_llm, calendar_store=store).handle(request_text, today=WED)
    return r.result["booked_event"], store.list_events("2026-12-03")


def test_stated_30_min_overrides_models_wrong_end_time(store):
    ev, stored = _booked(store, "book 30 min w/ Jane tmrw 3pm to review it", start_time="15:00", duration_minutes=60, end_time="16:00")
    assert (ev["start_time"], ev["end_time"]) == ("15:00", "15:30")
    assert [(e["start_time"], e["end_time"]) for e in stored] == [("15:00", "15:30")]


def test_stated_duration_agreeing_with_models_window_is_unchanged(store):
    ev, _ = _booked(store, "book 30 min w/ Jane tmrw 3pm", start_time="15:00", duration_minutes=30, end_time="15:30")
    assert (ev["start_time"], ev["end_time"]) == ("15:00", "15:30")


def test_explicit_end_time_in_request_is_never_overridden(store):
    ev, _ = _booked(store, "book Jane tmrw 3pm to 4pm", start_time="15:00", duration_minutes=60, end_time="16:00")
    assert (ev["start_time"], ev["end_time"]) == ("15:00", "16:00")


def test_explicit_range_wins_even_if_a_duration_is_also_mentioned(store):
    ev, _ = _booked(store, "book a 30 min slot with Jane tmrw from 3pm to 4pm", start_time="15:00", duration_minutes=60, end_time="16:00")
    assert (ev["start_time"], ev["end_time"]) == ("15:00", "16:00")


# --- Issue #66: a stated event count always matches the listed events --------


def _list_answer(store, n, reply):
    for i in range(n):
        store.create_event(TODAY, f"{9 + i:02d}:00", f"{9 + i:02d}:30", f"Meeting {i}")
    fake_llm = _FakeChatSummarizer(replies=[_parse_reply("list_events"), reply])
    return CalendarAgentGraph(llm=fake_llm, calendar_store=store).handle("what's on my calendar", today=TODAY).answer


@pytest.mark.parametrize(
    "reply, expected",
    [
        ("On December 8 you have three events scheduled: a, b, c and d.", "you have four events scheduled"),
        ("You have 2 meetings today: a, b, c, d.", "You have four meetings today"),
        ("There are five appointments: a, b, c, d.", "There are four appointments"),
        ("You've got a total of 3 events: a, b, c, d.", "You've got a total of four events"),
    ],
)
def test_wrong_event_count_in_reply_is_corrected(store, reply, expected):
    assert expected in _list_answer(store, 4, reply)


def test_correct_count_and_duration_phrases_are_left_alone(store):
    reply = "You have four events: a 45 minute meeting, a 30 minute call, and two more."
    assert _list_answer(store, 4, reply) == reply


def test_count_of_one_gets_singular_noun(store):
    assert "You have one event " in _list_answer(store, 1, "You have two events today: a.")


def test_zero_events_says_no(store):
    assert "You have no events" in _list_answer(store, 0, "You have three events today.")


# --- Issue #65: "this week" / "next week" resolve to Monday..Sunday in code --


@pytest.mark.parametrize(
    "today,phrase,first,last",
    [
        ("2026-12-09", "this week", "2026-12-07", "2026-12-13"),  # Wednesday
        ("2026-12-07", "this week", "2026-12-07", "2026-12-13"),  # Monday: week starts today
        ("2026-12-13", "this week", "2026-12-07", "2026-12-13"),  # Sunday: still that week
        ("2026-12-09", "next week", "2026-12-14", "2026-12-20"),
        ("2026-12-13", "next week", "2026-12-14", "2026-12-20"),  # Sunday -> the coming Monday
        ("2026-12-31", "this week", "2026-12-28", "2027-01-03"),  # crosses the year end
    ],
)
def test_week_phrases_resolve_monday_to_sunday(today, phrase, first, last):
    from calendar_agent import resolve_date_phrases

    dates = resolve_date_phrases(phrase, today)
    assert len(dates) == 7 and dates[0] == first and dates[-1] == last


def test_list_this_week_lists_every_day(store):
    store.create_event("2026-12-08", "10:00", "10:30", "Standup")
    store.create_event("2026-12-11", "15:00", "16:00", "Review")
    store.create_event("2026-12-15", "09:00", "09:30", "Next week thing")
    fake_llm = _FakeChatSummarizer(replies=[_parse_reply("list_events", date_phrase="this week", start_time=""), "ok"])
    r = CalendarAgentGraph(llm=fake_llm, calendar_store=store).handle("wut meetings i got this week", today="2026-12-09")
    days = r.result["days"]
    assert [d["date"] for d in days][0] == "2026-12-07" and len(days) == 7
    titles = [e["title"] for d in days for e in d["events"]]
    assert titles == ["Standup", "Review"]


def test_week_phrase_not_in_request_is_rejected(store):
    fake_llm = _FakeChatSummarizer(replies=[_parse_reply("list_events", date_phrase="this week", start_time="")])
    r = CalendarAgentGraph(llm=fake_llm, calendar_store=store).handle("what's on my calendar", today="2026-12-09")
    assert r.parsed["intent"] == "unavailable"


def test_single_day_lookup_unchanged_by_week_support(store):
    fake_llm = _FakeChatSummarizer(replies=[_parse_reply("list_events", date_phrase="2026-12-08", start_time=""), "ok"])
    r = CalendarAgentGraph(llm=fake_llm, calendar_store=store).handle("what's on dec 8", today="2026-12-09")
    assert "days" not in r.result and r.result["date"] == "2026-12-08"


def test_schedule_for_a_week_is_not_booked(store):
    fake_llm = _FakeChatSummarizer(replies=[_parse_reply("schedule", date_phrase="next week")])
    r = CalendarAgentGraph(llm=fake_llm, calendar_store=store).handle("book a call with Jane next week at 2pm", today="2026-12-09")
    assert r.parsed["intent"] == "unavailable"
    assert store.list_events("2026-12-14") == []


# --- #30: follow-ups. The agent is given one earlier turn as `context` ------------

CONTEXT = "User: what's on my calendar tomorrow\nAssistant: Tomorrow: 09:00 Standup with Dan, 10:30 Vendor review with Priya."
TOMORROW = "2026-12-01"


def _follow_reply(intent="check_availability", date_phrase="today", existing_event="", earlier_date="", start_time=""):
    return json.dumps({
        "existing_event": existing_event, "earlier_date": earlier_date, "intent": intent,
        "date_phrase": date_phrase, "start_time": start_time, "duration_minutes": 0, "title": "", "attendees": [],
    })


def _seed_tomorrow(store):
    store.create_event(TOMORROW, "09:00", "09:30", "Standup", ["Dan"])
    store.create_event(TOMORROW, "10:30", "11:00", "Vendor review", ["Priya"])


def test_the_second_meeting_with_no_date_uses_the_day_from_the_earlier_turn(store):
    _seed_tomorrow(store)
    reply = _follow_reply(existing_event="the second meeting", earlier_date="tomorrow")
    fake = _FakeChatSummarizer(replies=[reply, "The second one is Vendor review with Priya at 10:30."])
    r = CalendarAgentGraph(llm=fake, calendar_store=store).handle("Who is the second meeting with and what time?", today=TODAY, context=CONTEXT)

    assert r.parsed["intent"] == "list_events" and r.parsed["date"] == TOMORROW
    assert [e["title"] for e in r.result["events"]] == ["Standup", "Vendor review"]
    assert CONTEXT in fake.calls[0]["user_message"]
    assert "User request: Who is the second meeting with and what time?" in fake.calls[1]["user_message"]


def test_earlier_date_whose_words_are_not_in_the_earlier_turn_is_ignored(store):
    reply = _follow_reply(existing_event="the second meeting", earlier_date="next friday")
    r = CalendarAgentGraph(llm=_FakeChatSummarizer(replies=[reply, "ok"]), calendar_store=store).handle(
        "who is the second meeting with", today=TODAY, context=CONTEXT
    )
    assert r.parsed["date"] == TODAY


def test_a_date_the_request_names_itself_beats_the_earlier_turn(store):
    reply = _follow_reply(intent="list_events", date_phrase="today", earlier_date="tomorrow")
    r = CalendarAgentGraph(llm=_FakeChatSummarizer(replies=[reply, "ok"]), calendar_store=store).handle(
        "what is on my calendar today", today=TODAY, context=CONTEXT
    )
    assert r.parsed["date"] == TODAY


def test_earlier_date_is_not_used_without_context(store):
    reply = _follow_reply(intent="list_events", earlier_date="tomorrow")
    r = CalendarAgentGraph(llm=_FakeChatSummarizer(replies=[reply, "ok"]), calendar_store=store).handle("what is on my calendar", today=TODAY)
    assert r.parsed["date"] == TODAY


def test_a_question_about_an_existing_meeting_is_a_lookup_not_an_availability_check(store):
    store.create_event(TODAY, "10:30", "11:00", "Vendor review", ["Priya"])
    reply = _follow_reply(existing_event="the second meeting")
    r = CalendarAgentGraph(llm=_FakeChatSummarizer(replies=[reply, "ok"]), calendar_store=store).handle("who is the second meeting with", today=TODAY)
    assert r.parsed["intent"] == "list_events" and "suggested_slots" not in r.result


def test_existing_event_words_not_in_the_request_do_not_change_the_intent(store):
    reply = _follow_reply(existing_event="the second meeting")
    r = CalendarAgentGraph(llm=_FakeChatSummarizer(replies=[reply, "ok"]), calendar_store=store).handle("do I have time to meet", today=TODAY)
    assert r.parsed["intent"] == "check_availability"


def test_availability_wording_keeps_an_availability_check_even_with_an_existing_event(store):
    reply = _follow_reply(existing_event="my 3pm")
    r = CalendarAgentGraph(llm=_FakeChatSummarizer(replies=[reply, "ok"]), calendar_store=store).handle("am I free after my 3pm", today=TODAY)
    assert r.parsed["intent"] == "check_availability"


@pytest.mark.parametrize("bad", [["the second meeting"], 7, None, {"a": 1}])
def test_malformed_follow_up_fields_do_not_raise(store, bad):
    reply = _follow_reply(intent="list_events", existing_event=bad, earlier_date=bad)
    r = CalendarAgentGraph(llm=_FakeChatSummarizer(replies=[reply, "ok"]), calendar_store=store).handle("what is on my calendar", today=TODAY, context=CONTEXT)
    assert r.parsed["intent"] == "list_events" and r.parsed["date"] == TODAY


# --- #120: availability must show the booked event and honour the time of day ---

from calendar_agent import extract_day_window  # noqa: E402

_TMRW = "2026-12-01"  # TODAY is 2026-11-30


def _booked_3pm(store):
    store.create_event(_TMRW, "15:00", "15:45", "QA-TEST sync", ["Test Person"])


@pytest.mark.parametrize("text,window", [
    ("wat am i free tmrw aftrnoon? also fri", ("12:00", "17:00")),
    ("free tomorrow afternoon?", ("12:00", "17:00")),
    ("am i free in the morning", ("09:00", "12:00")),
    ("anything open this evening", ("17:00", "20:00")),
    ("am i free tomorrow", None),
    ("free in the morning or afternoon", None),
    ("", None),
])
def test_extract_day_window(text, window):
    assert extract_day_window(text) == window


def test_afternoon_availability_shows_busy_event_and_afternoon_slots(store):
    _booked_3pm(store)
    fake = _FakeChatSummarizer(replies=[_parse_reply("check_availability", date_phrase="tomorrow", start_time=""), "You're free tomorrow afternoon, no events are scheduled."])
    r = CalendarAgentGraph(llm=fake, calendar_store=store).handle("am i free tomorrow afternoon?", today=TODAY)
    assert [e["title"] for e in r.result["busy_events"]] == ["QA-TEST sync"]
    assert r.result["suggested_slots"] == ["12:00", "12:30", "13:00"]
    # the model's denial is replaced by the template, which names the busy event
    assert "15:00-15:45 QA-TEST sync" in r.answer and "no events are scheduled" not in r.answer


def test_afternoon_window_with_no_free_slot_reports_not_free(store):
    store.create_event(_TMRW, "12:00", "17:00", "Offsite")
    fake = _FakeChatSummarizer(replies=[_parse_reply("check_availability", date_phrase="tomorrow", start_time=""), "ok"])
    r = CalendarAgentGraph(llm=fake, calendar_store=store).handle("am i free tomorrow afternoon?", today=TODAY)
    assert r.result["suggested_slots"] == [] and r.result["free"] is False
    assert r.result["busy_events"][0]["title"] == "Offsite"


def test_no_day_word_keeps_business_hours_and_unrelated_busy_not_listed(store):
    _booked_3pm(store)
    fake = _FakeChatSummarizer(replies=[_parse_reply("check_availability", date_phrase="tomorrow", start_time=""), "ok"])
    r = CalendarAgentGraph(llm=fake, calendar_store=store).handle("am i free tomorrow?", today=TODAY)
    assert r.result["suggested_slots"] == ["09:00", "09:30", "10:00"] and "window" not in r.result
    assert len(r.result["busy_events"]) == 1  # whole business day: the 3pm event overlaps it


def test_morning_window_excludes_afternoon_event_from_busy(store):
    _booked_3pm(store)
    fake = _FakeChatSummarizer(replies=[_parse_reply("check_availability", date_phrase="tomorrow", start_time=""), "ok"])
    r = CalendarAgentGraph(llm=fake, calendar_store=store).handle("am i free tomorrow morning?", today=TODAY)
    assert r.result["busy_events"] == [] and r.result["suggested_slots"][0] == "09:00"


def test_availability_and_list_agree_on_the_same_event(store):
    _booked_3pm(store)
    a = CalendarAgentGraph(llm=_FakeChatSummarizer(replies=[_parse_reply("check_availability", date_phrase="tomorrow", start_time=""), "ok"]), calendar_store=store).handle("am i free tomorrow afternoon?", today=TODAY)
    b = CalendarAgentGraph(llm=_FakeChatSummarizer(replies=[_parse_reply("list_events", date_phrase="tomorrow", start_time=""), "ok"]), calendar_store=store).handle("show my events tomorrow", today=TODAY)
    assert a.result["busy_events"] == b.result["events"]


def test_two_days_availability_checks_each_day_not_one(store):
    _booked_3pm(store)
    fake = _FakeChatSummarizer(replies=[_parse_reply("check_availability", date_phrase="tmrw and fri", start_time=""), "No events are scheduled."])
    r = CalendarAgentGraph(llm=fake, calendar_store=store).handle("wat am i free tmrw aftrnoon? also fri", today=TODAY)
    assert r.status != "failed"
    assert [d["date"] for d in r.result["days"]] == [_TMRW, "2026-12-04"]
    assert r.result["days"][0]["busy_events"] and r.result["days"][1]["busy_events"] == []
    assert all(d["window"] == "12:00-17:00" for d in r.result["days"])
    assert "QA-TEST sync" in r.answer  # model's "nothing scheduled" replaced by template


def test_multi_day_availability_with_template_fallback(store):
    _booked_3pm(store)
    from groq_llm import GroqUnavailable
    # a down LLM would also fail the parse, so use one that parses then fails
    class _Once(_FakeChatSummarizer):
        def chat(self, s, u):
            if self.calls:
                self.calls.append(1)
                raise GroqUnavailable("down")
            return super().chat(s, u)
    fake = _Once(replies=[_parse_reply("check_availability", date_phrase="tomorrow and friday", start_time="")])
    r = CalendarAgentGraph(llm=fake, calendar_store=store).handle("am i free tomorrow and friday afternoon", today=TODAY)
    assert "Busy on 2026-12-01 (12:00-17:00): 15:00-15:45 QA-TEST sync." in r.answer
    assert "Free slots on 2026-12-04 (12:00-17:00)" in r.answer


def test_multi_day_booking_still_asks_for_one_day(store):
    fake = _FakeChatSummarizer(replies=[_parse_reply("schedule", date_phrase="tomorrow and friday", start_time="14:00")])
    r = CalendarAgentGraph(llm=fake, calendar_store=store).handle("book a meeting tomorrow and friday at 2pm", today=TODAY)
    assert r.parsed["kind"] == "multi_date" and store.list_events(_TMRW) == []


# --- #120 redo: typed time_window field + store-comparison reply check ---

from calendar_agent import _omits_busy_events, validate_time_window  # noqa: E402


def _tw_reply(evidence, window, date_phrase="tomorrow", intent="check_availability"):
    d = json.loads(_parse_reply(intent, date_phrase=date_phrase, start_time=""))
    d["time_window"] = {"evidence": evidence, "window": window}
    return json.dumps(d)


@pytest.mark.parametrize("field,request_text,expected", [
    ({"evidence": "after lunch", "window": "afternoon"}, "anything open tomorrow after lunch?", ("12:00", "17:00")),
    ({"evidence": "mornin", "window": "morning"}, "free tomorrow mornin", ("09:00", "12:00")),
    ({"evidence": "this evening", "window": "evening"}, "free this evening?", ("17:00", "20:00")),
    ({"evidence": "tonight", "window": "evening"}, "am i free tonight", ("17:00", "20:00")),
    # dropped: evidence not in the request (invented)
    ({"evidence": "in the afternoon", "window": "afternoon"}, "am i free tomorrow?", None),
    # dropped: quote has no day-part word
    ({"evidence": "tomorrow", "window": "afternoon"}, "am i free tomorrow?", None),
    # dropped: quote names a different window than the decision
    ({"evidence": "morning", "window": "evening"}, "free tomorrow morning", None),
    # dropped: request names two windows
    ({"evidence": "morning", "window": "morning"}, "free in the morning or afternoon", None),
    ({"evidence": "", "window": "none"}, "am i free tomorrow", None),
    ({"evidence": "afternoon", "window": "noonish"}, "free afternoon", None),
    ("afternoon", "free afternoon", None),
    (None, "free afternoon", None),
    ({"evidence": ["afternoon"], "window": "afternoon"}, "free afternoon", None),
])
def test_validate_time_window(field, request_text, expected):
    assert validate_time_window(field, request_text) == expected


def test_schema_window_catches_phrase_the_regex_misses(store):
    _booked_3pm(store)
    reply = _tw_reply("after lunch", "afternoon")
    r = CalendarAgentGraph(llm=_FakeChatSummarizer(replies=[reply, "ok"]), calendar_store=store).handle("anything open tomorrow after lunch?", today=TODAY)
    assert extract_day_window("anything open tomorrow after lunch?") is None
    assert r.result["window"] == "12:00-17:00" and r.result["busy_events"][0]["title"] == "QA-TEST sync"


def test_invented_schema_window_is_dropped_not_applied(store):
    reply = _tw_reply("in the afternoon", "afternoon")
    r = CalendarAgentGraph(llm=_FakeChatSummarizer(replies=[reply, "ok"]), calendar_store=store).handle("am i free tomorrow?", today=TODAY)
    assert "window" not in r.result and r.result["suggested_slots"][0] == "09:00"


def test_regex_backstop_still_applies_when_model_says_none(store):
    reply = _tw_reply("", "none")
    r = CalendarAgentGraph(llm=_FakeChatSummarizer(replies=[reply, "ok"]), calendar_store=store).handle("am i free tomorrow afternoon?", today=TODAY)
    assert r.result["window"] == "12:00-17:00"


def test_malformed_time_window_field_does_not_break_parse(store):
    d = json.loads(_parse_reply("check_availability", date_phrase="tomorrow", start_time=""))
    d["time_window"] = "afternoon"
    r = CalendarAgentGraph(llm=_FakeChatSummarizer(replies=[json.dumps(d), "ok"]), calendar_store=store).handle("am i free tomorrow?", today=TODAY)
    assert r.status != "failed" and "window" not in r.result


@pytest.mark.parametrize("date_phrase", ["tomorrow afternoon", "tomorrow in the afternoon", "afternoon tomorrow", ""])
def test_window_word_in_date_phrase_still_parses_the_day(store, date_phrase):
    _booked_3pm(store)
    r = CalendarAgentGraph(llm=_FakeChatSummarizer(replies=[_parse_reply("check_availability", date_phrase=date_phrase, start_time=""), "ok"]), calendar_store=store).handle("am i free tomorrow afternoon?", today=TODAY)
    assert r.status != "failed" and r.result["date"] == _TMRW and r.result["window"] == "12:00-17:00"


def test_fenced_json_reply_is_read(store):
    fenced = "Here you go:\n```json\n" + _parse_reply("list_events", date_phrase="tomorrow", start_time="") + "\n```"
    r = CalendarAgentGraph(llm=_FakeChatSummarizer(replies=[fenced, "ok"]), calendar_store=store).handle("show my events tomorrow", today=TODAY)
    assert r.parsed["intent"] == "list_events" and r.parsed["date"] == _TMRW


@pytest.mark.parametrize("raw", ["not json at all", "[1, 2]", "", "{broken"])
def test_unreadable_parse_reply_still_degrades_to_parse_error(store, raw):
    r = CalendarAgentGraph(llm=_FakeChatSummarizer(replies=[raw]), calendar_store=store).handle("am i free tomorrow afternoon?", today=TODAY)
    assert r.status == "failed" and r.answer


def test_wrong_explicit_date_is_not_rescued_by_request_words(store):
    # "tuesday december 7" is a real contradiction; do not guess "tuesday" from the request
    r = CalendarAgentGraph(llm=_FakeChatSummarizer(replies=[_parse_reply("check_availability", date_phrase="tuesday december 7", start_time="")]), calendar_store=store).handle("am i free tuesday december 7", today=TODAY)
    assert r.status == "failed"


_BUSY = {"busy_events": [{"title": "QA-TEST sync", "start_time": "15:00", "end_time": "15:45"}]}


@pytest.mark.parametrize("answer,omits", [
    ("Your day is wide open tomorrow afternoon!", True),
    ("Nothing on the books, you are clear.", True),
    ("Your afternoon looks totally free.", True),
    ("", True),
    ("You have the QA-TEST sync; free at 12:00.", False),
    ("Busy at 15:00, free before that.", False),
    ("You have something at 3pm.", False),
    ("You have something at 3:00 PM.", False),
    ("Free at 1:15pm only.", True),  # 3pm is not 1:15pm
    ("Free at 115:00.", True),
])
def test_omits_busy_events_compares_reply_to_store(answer, omits):
    assert _omits_busy_events(answer, _BUSY) is omits


def test_omits_check_needs_every_busy_event_and_ignores_no_busy():
    two = {"busy_events": [{"title": "A", "start_time": "09:00", "end_time": "10:00"}, {"title": "Standup", "start_time": "16:30", "end_time": "17:00"}]}
    assert _omits_busy_events("You have A at 9am.", two) is True
    assert _omits_busy_events("You have A and Standup.", two) is False
    assert _omits_busy_events("anything", {"busy_events": []}) is False
    assert _omits_busy_events("anything", {"suggested_slots": []}) is False


def test_wide_open_denial_is_replaced_by_template(store):
    _booked_3pm(store)
    fake = _FakeChatSummarizer(replies=[_parse_reply("check_availability", date_phrase="tomorrow", start_time=""), "Your day is wide open, grab any time you like."])
    r = CalendarAgentGraph(llm=fake, calendar_store=store).handle("am i free tomorrow afternoon?", today=TODAY)
    assert "15:00-15:45 QA-TEST sync" in r.answer and "wide open" not in r.answer


def test_reply_naming_the_event_by_time_is_kept(store):
    _booked_3pm(store)
    fake = _FakeChatSummarizer(replies=[_parse_reply("check_availability", date_phrase="tomorrow", start_time=""), "You have a meeting at 3pm; 12:00 to 13:00 is free."])
    r = CalendarAgentGraph(llm=fake, calendar_store=store).handle("am i free tomorrow afternoon?", today=TODAY)
    assert r.answer.startswith("You have a meeting at 3pm")


def test_multi_day_reply_missing_one_days_event_is_replaced(store):
    _booked_3pm(store)
    store.create_event("2026-12-04", "13:00", "13:30", "Training refresher")
    fake = _FakeChatSummarizer(replies=[_parse_reply("check_availability", date_phrase="tmrw and fri", start_time=""), "Tomorrow you have the QA-TEST sync. Friday is clear."])
    r = CalendarAgentGraph(llm=fake, calendar_store=store).handle("am i free tmrw and fri afternoon", today=TODAY)
    assert "Training refresher" in r.answer
