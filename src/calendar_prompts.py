"""Shared prompt text for the Calendar agent (calendar_agent.py). Mirrors
research_prompts.py's shape (one *_SYSTEM_PROMPT constant + one
build_*_message function per LLM call). Both calls use
BedrockSummarizer/GroqSummarizer's generic .chat() method, same as
research_prompts.py/orchestrator_prompts.py.
"""
import json

from agent_common import context_block

# `today` is injected by the caller (CalendarAgentGraph.handle's `today`
# param, defaulting to the real date) and passed through to the model
# for context, but NOT for it to do date arithmetic with — this
# project measured the model's own relative-date math to be unreliable
# ("next Tuesday" resolved to an actual Saturday), so the model only
# extracts the date phrase verbatim; calendar_agent.py's
# resolve_date_phrase() does the actual resolution in code. See that
# function's docstring and edit-calendar-agent for the full history.
PARSE_REQUEST_SYSTEM_PROMPT = (
    "You read a user's calendar-related request and return ONLY a JSON "
    "object (no markdown, no commentary) with these keys:\n"
    '- "existing_event": the exact words in the request that point at a '
    'meeting that is already on the calendar ("the second meeting", '
    '"my 3pm", "that one"), otherwise "".\n'
    '- "earlier_date": only when an "Earlier conversation" is given AND '
    "the request names no date of its own but clearly continues it (e.g. "
    '"the second meeting" after a list for tomorrow): the date words '
    'copied exactly from the earlier conversation (e.g. "tomorrow"); '
    'otherwise "".\n'
    '- "intent": one of "schedule", "check_availability", "list_events", '
    'or "none" if the request is not clearly one of those (gibberish, '
    "punctuation only, a greeting, or something unrelated) — never guess "
    "an intent for a request that doesn't ask for one. Use \"modify\" for "
    "any request to cancel, delete, move, or reschedule an existing "
    "event.\n"
    'Use "list_events" for "what\'s on my calendar", "show my events", '
    '"list my meetings" style requests; "check_availability" only for '
    '"am I free"/"is X open" style requests.\n'
    '- "time_window": {"evidence": ..., "window": ...}. Fill "evidence" '
    "FIRST: the exact words in the request that name a part of the day "
    '("afternoon", "this evening", "after lunch", "in the morning"), or "" '
    'if it names none. Then "window" is one of "morning", "afternoon", '
    '"evening", or "none" (always "none" when evidence is ""). Do not put '
    'these words in "date_phrase".\n'
    '- "date_phrase": the exact word(s) in the request that refer to a '
    'date, lowercased — e.g. "today", "tomorrow", "next tuesday", '
    '"this friday", several days joined by "and" (e.g. "thursday and '
    'friday"), a whole week as "this week" or "next week", an explicit month and day exactly as written (e.g. "monday december 7", "dec 7"), or an explicit "YYYY-MM-DD" if the user gave one in '
    "that exact form. Do NOT calculate an actual calendar date yourself "
    "— just extract the phrase as written. Required for every intent; "
    'if the request names no date at all, use "today".\n'
    '- "start_time": a 24-hour "HH:MM" string if the request names or '
    'implies a specific time, otherwise "". Never invent one.\n'
    '- "end_time": a 24-hour "HH:MM" string ONLY if the request names an '
    'explicit end time ("from 5pm to 4pm"), otherwise "".\n'
    '- "duration_minutes": an integer. Use the request\'s own duration '
    "if given, otherwise 30 for \"schedule\", otherwise 0.\n"
    '- "title": a short meeting title for "schedule" requests (invent '
    'a reasonable one if none was given, e.g. "Meeting with Jane"); if the '
    'request names a topic ("about the SAR review"), include it in the '
    'title. Otherwise "".\n'
    '- "attendees": a list of attendee names/emails mentioned, or [] if '
    "none.\n"
    "Only use information actually present in the request — never "
    "invent a time, title, or attendee the request doesn't support."
)


def build_parse_request_message(request: str, today: str, context: str = "") -> str:
    return (
        f"{context_block(context)}Today's date: {today}\nUser request: {request}\n\n"
        "Return the JSON object described above."
    )


CALENDAR_SYNTHESIS_SYSTEM_PROMPT = (
    "You write a short, natural-language reply to a user's calendar "
    "request, given the structured outcome of looking it up against "
    "their calendar. Be direct and conversational — state what "
    "happened (booked, free, conflict, or the list of events) without "
    "repeating the raw JSON. If a conflict or suggested alternative "
    "times are present, mention them. Always end with one short line "
    "noting this is a local demo calendar, not a connected real one. "
    "Never invent an event, time, or attendee not present in the data "
    "you're given. If the user's request asks about one particular event "
    '(e.g. "the second meeting", "who is it with"), answer that directly '
    "from the events in the data, counting them in the order given. If the "
    "data has busy_events, those are scheduled events: never say nothing is "
    "scheduled, and offer only the suggested_slots given (they are already "
    "inside the window the user asked about)."
)


def build_synthesis_message(parsed: dict, result: dict, request: str = "") -> str:
    asked = f"User request: {request}\n" if request else ""
    return (
        f"{asked}Parsed request: {json.dumps(parsed)}\n"
        f"Calendar lookup result: {json.dumps(result)}\n\n"
        "Write the reply described above."
    )
