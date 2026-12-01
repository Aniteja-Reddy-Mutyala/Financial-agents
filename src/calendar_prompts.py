"""Shared prompt text for the Calendar agent (calendar_agent.py). Mirrors
research_prompts.py's shape (one *_SYSTEM_PROMPT constant + one
build_*_message function per LLM call). Both calls use
BedrockSummarizer/GroqSummarizer's generic .chat() method, same as
research_prompts.py/orchestrator_prompts.py.
"""
import json

# `today` is injected by the caller (CalendarAgentGraph.handle's `today`
# param, defaulting to the real date) rather than baked in here, so
# relative phrases ("next Tuesday") resolve deterministically and tests
# can fix `today` — see calendar_agent.py's parse_request_node.
PARSE_REQUEST_SYSTEM_PROMPT = (
    "You read a user's calendar-related request and return ONLY a JSON "
    "object (no markdown, no commentary) with these keys:\n"
    '- "intent": one of "schedule", "check_availability", "list_events".\n'
    '- "date": the single date the request concerns, as "YYYY-MM-DD", '
    "resolved from today's date and any relative phrasing (\"next "
    "Tuesday\", \"tomorrow\"). Required for every intent.\n"
    '- "start_time": a 24-hour "HH:MM" string if the request names or '
    'implies a specific time, otherwise "".\n'
    '- "duration_minutes": an integer. Use the request\'s own duration '
    "if given, otherwise 30 for \"schedule\", otherwise 0.\n"
    '- "title": a short meeting title for "schedule" requests (invent '
    'a reasonable one if none was given, e.g. "Meeting with Jane"), '
    'otherwise "".\n'
    '- "attendees": a list of attendee names/emails mentioned, or [] if '
    "none.\n"
    "Only use information in the request and today's date — never "
    "invent a date or time the request doesn't support."
)


def build_parse_request_message(request: str, today: str) -> str:
    return f"Today's date: {today}\nUser request: {request}\n\nReturn the JSON object described above."


CALENDAR_SYNTHESIS_SYSTEM_PROMPT = (
    "You write a short, natural-language reply to a user's calendar "
    "request, given the structured outcome of looking it up against "
    "their calendar. Be direct and conversational — state what "
    "happened (booked, free, conflict, or the list of events) without "
    "repeating the raw JSON. If a conflict or suggested alternative "
    "times are present, mention them. Always end with one short line "
    "noting this is a local demo calendar, not a connected real one. "
    "Never invent an event, time, or attendee not present in the data "
    "you're given."
)


def build_synthesis_message(parsed: dict, result: dict) -> str:
    return (
        f"Parsed request: {json.dumps(parsed)}\n"
        f"Calendar lookup result: {json.dumps(result)}\n\n"
        "Write the reply described above."
    )
