"""Calendar agent — a fourth, fully independent domain agent alongside
agents.py's ComplianceAgentGraph and research_agent.py's
ResearchAgentGraph (see .claude/skills/edit-calendar-agent). Scope
confirmed with the user before this was built: a **local-simulation**
calendar (src/calendar_store.py — JSON-file-backed, no OAuth/real API)
with a **scheduling-assistant** capability — parse a natural-language
request, check availability against the local store, and book or
propose alternatives.

Given a request like "book a 30 minute meeting with Jane next Tuesday
at 2pm", "am I free next Tuesday afternoon", or "what's on my calendar
next week", it classifies the intent and extracts date/time/duration/
title/attendees in one LLM call, looks the slot up in CalendarStore,
and either books it, proposes free alternatives on conflict, reports
availability, or lists events — then synthesizes a natural reply.

Graph shape:

    parse_request --[intent=schedule, free]--------> book_event -----[ok]----> synthesize --> END
    parse_request --[intent=schedule, conflict]----> propose_alternatives --[ok]--> synthesize --> END
    parse_request --[intent=check_availability]-----> check_availability --[free]--------> synthesize --> END
                                                                           --[conflict]----> propose_alternatives --[ok]--> synthesize --> END
    parse_request --[intent=list_events]------------> list_events ----[ok]----> synthesize --> END
    parse_request --[parse failed / unknown intent]--> parse_error ---> END
    (any store-touching node, on a corrupted/unreadable store) --[store error]--> store_error --> END

Deliberately does NOT share agents.py's/research_agent.py's state or
node functions, but DOES share agent_common.py's default_llm()/
log_step()/Langfuse helpers (as `_default_llm`/`_log`/etc. here, same
names every other agent uses), and the `.chat()` method
BedrockSummarizer/GroqSummarizer already expose for the Research agent
— no new LLM method needed.
"""
import json
import re
from datetime import date as _date
from datetime import datetime, timedelta
from types import SimpleNamespace
from typing import List, Optional, TypedDict, Union

from langgraph.graph import END, StateGraph

from agent_common import STATUS_FAILED, STATUS_OK
from agent_common import default_llm as _default_llm
from agent_common import get_langfuse_handler as _get_langfuse_handler
from agent_common import log_step as _log
from agent_common import traced_invocation as _traced_invocation
from bedrock_llm import BedrockSummarizer, BedrockUnavailable
from calendar_prompts import (
    CALENDAR_SYNTHESIS_SYSTEM_PROMPT,
    PARSE_REQUEST_SYSTEM_PROMPT,
    build_parse_request_message,
    build_synthesis_message,
)
from calendar_store import CalendarStore, CalendarStoreError
from groq_llm import GroqSummarizer, GroqUnavailable

Chatter = Union[BedrockSummarizer, GroqSummarizer]
ChatterUnavailable = (BedrockUnavailable, GroqUnavailable)
# A corrupted/unreadable data/calendar_events.json (OSError, bad JSON) or a
# malformed store request (CalendarStoreError) — distinct from ChatterUnavailable,
# but handled the same way: degrade to a static answer, never crash .handle().
StoreUnavailable = (OSError, json.JSONDecodeError, CalendarStoreError)

VALID_INTENTS = {"schedule", "check_availability", "list_events"}

# A "what's on my calendar" style request is a list, not an availability
# check — the LLM sometimes picks check_availability for it (e2e case
# lookup:list), so correct it in code when no specific time was named.
_LIST_PHRASE_RE = re.compile(r"\b(what'?s|what is|what do i have|show|list|agenda|schedule for|events?)\b", re.I)
_AVAILABILITY_PHRASE_RE = re.compile(r"\b(free|available|availability|open|busy)\b", re.I)

# today/tomorrow/yesterday plus bare or "next"/"this"/"coming"-qualified
# weekday names — the deliberately small, deterministic vocabulary
# resolve_date_phrase() understands. Anything else (an absolute "December
# 5th", "in 3 days", etc.) is out of scope for this demo and raises
# ValueError, same as any other malformed parse (see parse_request_node).
_WEEKDAYS = ("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday")
_WEEKDAY_PHRASE_RE = re.compile(r"(?:next|this|coming)?\s*(" + "|".join(_WEEKDAYS) + r")$")

# Common casual abbreviations/misspellings, normalised in code (the LLM
# often echoes them back verbatim -- "tmrw" used to fail resolution).
_DATE_ALIASES = {
    "tmrw": "tomorrow", "tmr": "tomorrow", "tmw": "tomorrow", "tom": "tomorrow",
    "tomorow": "tomorrow", "tommorow": "tomorrow", "tommorrow": "tomorrow",
    "2morrow": "tomorrow", "2moro": "tomorrow", "tonight": "today", "tod": "today",
    "mon": "monday", "tue": "tuesday", "tues": "tuesday", "wed": "wednesday",
    "thu": "thursday", "thur": "thursday", "thurs": "thursday", "fri": "friday",
    "sat": "saturday", "sun": "sunday",
}
_DATE_LIST_SPLIT_RE = re.compile(r"\s*(?:,|&|/|\+|\band\b)\s*")
MAX_DATES = 7

# Cancel / reschedule / edit requests. The local store only appends events,
# so these are answered with an honest "not supported" (kind
# "unsupported_action") instead of the generic "rephrase" parse error.
_UNSUPPORTED_ACTION_RE = re.compile(
    r"\b(cancel(?:l?ed|l?ing)?|re-?schedul\w*|postpone\w*|call(?:ing)? off|"
    r"(?:move|push|shift|change|edit|update|delete|remove|drop)\b[^.?!]{0,40}\b(?:meeting|call|event|appointment|review|invite))",
    re.I,
)
_TOPIC_RE = re.compile(r"\b(?:about|regarding|re:)\s+(.+)", re.I)
_TOPIC_STOP_RE = re.compile(
    r"\b(?:tomorrow|tmrw|tmr|today|tonight|next|this|at|on|for|with|from|by|"
    r"monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b|w/|[,.;!?]|\b\d{1,2}(?::\d{2})?\s*(?:am|pm)\b",
    re.I,
)


def resolve_date_phrase(phrase: str, today: str) -> str:
    """Resolves a small, fixed vocabulary of relative-date phrases
    ("today", "tomorrow", "next tuesday", "this friday", ...) against
    `today` (a "YYYY-MM-DD" string) entirely in code — deterministic,
    not left to the LLM's own date arithmetic, which was measured to be
    unreliable (see edit-calendar-agent / README's "Honest limitations"
    history: "next Tuesday" resolved to an actual Saturday more than
    once). An already-ISO-formatted phrase passes straight through
    (covers the case where the user names an explicit date and the LLM
    just echoes it back unchanged).

    A bare or "next"/"this"/"coming"-qualified weekday name always
    resolves to the **nearest occurrence of that weekday strictly after
    today** (1-7 days ahead, never today itself) — this project's fixed
    convention for an inherently ambiguous phrase ("next Tuesday" said
    on a Monday could plausibly mean tomorrow or the Tuesday after),
    chosen because it matches the more common casual-English reading
    and, unlike the LLM's own attempt, is at least consistent every
    time. Raises ValueError for anything outside this vocabulary —
    callers treat that exactly like any other malformed parse result.
    """
    phrase = phrase.strip().lower()
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", phrase):
        return phrase

    today_date = datetime.strptime(today, "%Y-%m-%d").date()
    if phrase == "today":
        return today_date.isoformat()
    if phrase == "tomorrow":
        return (today_date + timedelta(days=1)).isoformat()
    if phrase == "yesterday":
        return (today_date - timedelta(days=1)).isoformat()

    match = _WEEKDAY_PHRASE_RE.fullmatch(phrase)
    if match:
        target = _WEEKDAYS.index(match.group(1))
        days_ahead = (target - today_date.weekday() - 1) % 7 + 1
        return (today_date + timedelta(days=days_ahead)).isoformat()

    raise ValueError(f"can't resolve date phrase {phrase!r} against today={today!r}")


def resolve_date_phrases(phrase: str, today: str) -> List[str]:
    """Like resolve_date_phrase but accepts a list ("thursday and friday",
    "mon, wed"), returning de-duplicated ISO dates in order. Common
    abbreviations (tmrw, thurs, ...) are normalised first. Any one
    unresolvable part raises ValueError."""
    parts = [p for p in _DATE_LIST_SPLIT_RE.split(phrase.strip().lower()) if p]
    if not parts:
        raise ValueError(f"can't resolve date phrase {phrase!r} against today={today!r}")
    dates: List[str] = []
    for part in parts[:MAX_DATES]:
        words = part.split()
        if words:
            words[-1] = _DATE_ALIASES.get(words[-1], words[-1])
        d = resolve_date_phrase(" ".join(words), today)
        if d not in dates:
            dates.append(d)
    return dates


def _with_topic(title: str, request: str) -> str:
    """Guarantee (in code) that an "about X" topic named in the request
    survives into the title -- the LLM tends to emit a generic "Meeting
    with Jane"."""
    m = _TOPIC_RE.search(request)
    if not m:
        return title
    rest = m.group(1).strip()
    stop = _TOPIC_STOP_RE.search(rest)
    topic = (rest[: stop.start()] if stop else rest).strip()
    topic = re.sub(r"^(?:the|a|an|our|my)\s+", "", topic, flags=re.I).strip()
    if not topic or topic.lower() in (title or "").lower():
        return title
    return f"{title}: {topic}" if title else topic


class CalendarState(TypedDict, total=False):
    request: str
    today: str
    parsed: dict
    result: dict
    answer: str
    status: str
    trace: List[str]


# --- Node functions ---------------------------------------------------------


def _add_minutes(hhmm: str, minutes: int) -> str:
    return (datetime.strptime(hhmm, "%H:%M") + timedelta(minutes=minutes)).strftime("%H:%M")


def _valid_hhmm(value) -> str:
    """A well-formed 24-hour "HH:MM" string, else "" (LLM output is untrusted)."""
    try:
        return datetime.strptime(str(value or "").strip(), "%H:%M").strftime("%H:%M")
    except ValueError:
        return ""


def _minutes(hhmm: str) -> int:
    t = datetime.strptime(hhmm, "%H:%M")
    return t.hour * 60 + t.minute


def _unsupported(state: CalendarState, kind: str, error: str) -> dict:
    parsed = {"intent": "unavailable", "error": error, "kind": kind}
    return {"parsed": parsed, "trace": _log(state, "CalendarOrchestrator", f"request not actionable ({error})")}


def parse_request_node(state: CalendarState, *, llm: Chatter) -> dict:
    if _UNSUPPORTED_ACTION_RE.search(state["request"]):
        # Deterministic guard before any LLM call: the local store can't
        # cancel/move events, so never let this fall through to a
        # misleading mis-parse ("from X to Y" read as a time range).
        return _unsupported(state, "unsupported_action", "cancelling or rescheduling is not supported")
    try:
        raw = llm.chat(PARSE_REQUEST_SYSTEM_PROMPT, build_parse_request_message(state["request"], state["today"]))
        parsed = json.loads(raw)
        if parsed.get("intent") in ("cancel", "reschedule", "modify"):
            return _unsupported(state, "unsupported_action", "cancelling or rescheduling is not supported")
        if parsed.get("intent") not in VALID_INTENTS or not parsed.get("date_phrase"):
            raise ValueError(f"malformed parse result: {parsed!r}")
        # The LLM only extracts the date phrase verbatim — resolving it
        # against today's real date happens here, in code, not inside
        # the model's own (measured-unreliable) date arithmetic.
        dates = resolve_date_phrases(parsed.pop("date_phrase"), state["today"])
        parsed["date"] = dates[0]
        if len(dates) > 1:
            parsed["dates"] = dates
        if parsed["intent"] == "schedule" and parsed["date"] < state["today"]:
            # Only "schedule" is rejected for a past date — booking a
            # meeting in the past is never useful. "check_availability"/
            # "list_events" for a past date are legitimate ("was I free
            # yesterday", "what was on my calendar last Monday") and must
            # NOT hit this guard. ISO "YYYY-MM-DD" strings compare
            # correctly as plain strings, no date parsing needed here.
            raise ValueError(f"resolved date {parsed['date']} is in the past (today is {state['today']})")
    except (BedrockUnavailable, GroqUnavailable, ValueError, json.JSONDecodeError) as exc:
        # Nothing structured to route on — covers both "the LLM call
        # itself failed" and "it returned something we can't act on."
        # Same "don't let a bad parse guess further downstream" principle
        # as the compliance agent's verifier/escalate split, collapsed
        # here into one parsed["intent"]="unavailable" sentinel since
        # there's only one next step (parse_error) either way.
        parsed = {"intent": "unavailable", "error": str(exc)}
        trace = _log(state, "CalendarOrchestrator", f"parse failed ({exc})")
        return {"parsed": parsed, "trace": trace}

    parsed["start_time"] = _valid_hhmm(parsed.get("start_time"))
    parsed["end_time"] = _valid_hhmm(parsed.pop("end_time", ""))
    parsed.setdefault("duration_minutes", 30 if parsed["intent"] == "schedule" else 0)
    parsed.setdefault("title", "")
    parsed.setdefault("attendees", [])
    if parsed["intent"] == "schedule":
        parsed["title"] = _with_topic(parsed["title"], state["request"])

    if (
        parsed["intent"] == "check_availability"
        and not parsed["start_time"]
        and _LIST_PHRASE_RE.search(state["request"])
        and not _AVAILABILITY_PHRASE_RE.search(state["request"])
    ):
        parsed["intent"] = "list_events"

    problem = None
    if "dates" in parsed and parsed["intent"] != "list_events":
        problem = ("multi_date", "several dates were given")
    if problem is None and parsed["start_time"] and parsed["end_time"]:
        span = _minutes(parsed["end_time"]) - _minutes(parsed["start_time"])
        if span <= 0:
            problem = (
                "invalid_range",
                f"end time {parsed['end_time']} is not after start time {parsed['start_time']}",
            )
        else:
            parsed["duration_minutes"] = span
    if problem is None and parsed["intent"] == "schedule" and not parsed["start_time"]:
        problem = ("missing_time", "no start time was given")
    if problem:
        parsed = {"intent": "unavailable", "error": problem[1], "kind": problem[0]}
        trace = _log(state, "CalendarOrchestrator", f"request not actionable ({problem[1]})")
        return {"parsed": parsed, "trace": trace}
    trace = _log(state, "CalendarOrchestrator", f"parsed -> {parsed}")
    return {"parsed": parsed, "trace": trace}


def route_after_parse(state: CalendarState) -> str:
    intent = state["parsed"].get("intent")
    if intent == "list_events":
        return "list_events"
    if intent in ("schedule", "check_availability"):
        return "check_availability"
    return "parse_error"


def parse_error_node(state: CalendarState) -> dict:
    error = state["parsed"].get("error", "unknown")
    kind = state["parsed"].get("kind")
    if kind == "unsupported_action":
        answer = (
            "I can't cancel, reschedule, or edit events: this local calendar can only book new "
            "events, check availability, and list a day's events. Nothing was changed. "
            "If you want a new time, ask me to book it as a new event (the old one will stay "
            "on the calendar)."
        )
    elif kind == "multi_date":
        answer = (
            "I can list events across several days, but booking or checking a specific time "
            "works one day at a time. Which single day did you mean?"
        )
    elif kind == "invalid_range":
        answer = (
            f"I didn't book anything: the {error}. Please give an end time that is after the start time."
        )
    elif kind == "missing_time":
        answer = (
            "I didn't book anything: I need a start time for the meeting "
            "(and a date if it isn't today). What day and time should I schedule it?"
        )
    elif "in the past" in error:
        # A distinct cause from a genuine parse failure — the request
        # WAS understood, it just named a date that's already gone for
        # a "schedule" intent. Don't tell the user to "rephrase with a
        # specific date" when they already gave one.
        answer = f"I can't schedule a meeting in the past ({error}). Did you mean a future date instead?"
    else:
        # The raw parse error goes to the trace only, not the user-facing answer.
        answer = (
            "I couldn't understand that calendar request well enough to act on it. "
            "Could you rephrase it with a specific date?"
        )
    trace = _log(state, "CalendarSummarizer", f"parse error ({error}) — static fallback answer")
    return {"answer": answer, "status": STATUS_FAILED, "trace": trace}


def check_availability_node(state: CalendarState, *, calendar_store: CalendarStore) -> dict:
    parsed = state["parsed"]
    date, duration = parsed["date"], parsed.get("duration_minutes") or 30
    start_time = parsed.get("start_time") or ""

    try:
        if not start_time:
            # No specific time named — report the day's free slots rather
            # than checking one exact slot for a conflict.
            slots = calendar_store.suggest_slots(date, duration)
            result = {"date": date, "duration_minutes": duration, "free": bool(slots), "suggested_slots": slots}
            trace = _log(state, "CalendarVerifier", f"no specific time given — {len(slots)} free slot(s) found")
            return {"result": result, "trace": trace}

        end_time = _add_minutes(start_time, duration)
        conflict = calendar_store.find_conflict(date, start_time, end_time)
    except StoreUnavailable as exc:
        trace = _log(state, "CalendarVerifier", f"calendar store unavailable ({exc})")
        return {"result": {"error": str(exc)}, "trace": trace}

    result = {
        "date": date,
        "start_time": start_time,
        "end_time": end_time,
        "duration_minutes": duration,
        "free": conflict is None,
    }
    if conflict:
        result["conflict"] = conflict
    trace = _log(state, "CalendarVerifier", f"free={result['free']}" + (f", conflict={conflict}" if conflict else ""))
    return {"result": result, "trace": trace}


def route_after_availability(state: CalendarState) -> str:
    if "error" in state["result"]:
        return "store_error"
    if not state["result"]["free"]:
        return "propose_alternatives"
    return "book_event" if state["parsed"]["intent"] == "schedule" else "synthesize"


def store_error_node(state: CalendarState) -> dict:
    # Mirrors parse_error_node's "don't let a bad step guess further
    # downstream" principle: a store failure means there's nothing
    # structured left to synthesize a reply from, so go straight to a
    # static answer rather than attempting the synthesize LLM call.
    error = state["result"].get("error", "unknown")
    answer = (
        "I couldn't reach the local calendar store, so I can't check or update your "
        f"calendar right now (reason: {error}). Please try again in a moment."
    )
    trace = _log(state, "CalendarSummarizer", "calendar store error — static fallback answer")
    return {"answer": answer, "status": STATUS_FAILED, "trace": trace}


def route_after_store_op(state: CalendarState) -> str:
    return "store_error" if "error" in state["result"] else "synthesize"


def propose_alternatives_node(state: CalendarState, *, calendar_store: CalendarStore) -> dict:
    result = dict(state["result"])
    try:
        if "suggested_slots" not in result:
            result["suggested_slots"] = calendar_store.suggest_slots(result["date"], result["duration_minutes"])
    except StoreUnavailable as exc:
        trace = _log(state, "CalendarPlanner", f"calendar store unavailable ({exc})")
        return {"result": {"error": str(exc)}, "trace": trace}
    trace = _log(state, "CalendarPlanner", f"proposed alternatives: {result['suggested_slots']}")
    return {"result": result, "trace": trace}


def book_event_node(state: CalendarState, *, calendar_store: CalendarStore) -> dict:
    parsed, result = state["parsed"], state["result"]
    try:
        event = calendar_store.create_event(
            parsed["date"], result["start_time"], result["end_time"], parsed["title"], parsed.get("attendees")
        )
    except StoreUnavailable as exc:
        trace = _log(state, "CalendarSummarizer", f"calendar store unavailable ({exc})")
        return {"result": {"error": str(exc)}, "trace": trace}
    trace = _log(state, "CalendarSummarizer", f"booked event: {event}")
    return {"result": {**result, "booked_event": event}, "trace": trace}


def list_events_node(state: CalendarState, *, calendar_store: CalendarStore) -> dict:
    parsed = state["parsed"]
    try:
        if "dates" in parsed:
            days = [{"date": d, "events": calendar_store.list_events(d)} for d in parsed["dates"]]
            trace = _log(state, "CalendarRetriever", f"listed {len(days)} days")
            return {"result": {"date": parsed["date"], "days": days}, "trace": trace}
        events = calendar_store.list_events(parsed["date"])
    except StoreUnavailable as exc:
        trace = _log(state, "CalendarRetriever", f"calendar store unavailable ({exc})")
        return {"result": {"error": str(exc)}, "trace": trace}
    trace = _log(state, "CalendarRetriever", f"found {len(events)} event(s) on {parsed['date']}")
    return {"result": {"date": parsed["date"], "events": events}, "trace": trace}


def _template_draft(state: CalendarState) -> str:
    """Non-LLM fallback — branches on which structured result field is
    present, same "render the structured data directly" pattern as
    research_agent.py's _template_draft."""
    result = state.get("result", {})
    lines = []
    if "booked_event" in result:
        e = result["booked_event"]
        lines.append(f"Booked '{e['title']}' on {e['date']} {e['start_time']}-{e['end_time']}.")
    elif "days" in result:
        for day in result["days"]:
            if not day["events"]:
                lines.append(f"No events found on {day['date']}.")
            else:
                lines.append(f"Events on {day['date']}:")
                for e in day["events"]:
                    lines.append(f"  • {e['start_time']}-{e['end_time']}: {e['title']}")
    elif "events" in result:
        if not result["events"]:
            lines.append(f"No events found on {result['date']}.")
        else:
            lines.append(f"Events on {result['date']}:")
            for e in result["events"]:
                lines.append(f"  • {e['start_time']}-{e['end_time']}: {e['title']}")
    elif result.get("free") is False:
        lines.append(f"That time on {result['date']} is not free (conflicts with an existing event).")
        if result.get("suggested_slots"):
            lines.append("Free alternatives: " + ", ".join(result["suggested_slots"]))
        else:
            lines.append("No free alternatives found that day.")
    elif result.get("free") is True:
        if result.get("suggested_slots"):
            lines.append(f"Free slots on {result['date']}: " + ", ".join(result["suggested_slots"]))
        else:
            lines.append(f"You're free on {result['date']} at {result.get('start_time', '')}.")
    else:
        lines.append("Nothing to report.")
    lines.append("(Local demo calendar — not connected to a real calendar.)")
    return "\n".join(lines)


def synthesize_node(state: CalendarState, *, llm: Chatter) -> dict:
    try:
        answer = llm.chat(CALENDAR_SYNTHESIS_SYSTEM_PROMPT, build_synthesis_message(state["parsed"], state["result"]))
        trace = _log(state, "CalendarSummarizer", f"generated via {llm.model_id}")
    except ChatterUnavailable as exc:
        answer = _template_draft(state)
        trace = _log(state, "CalendarSummarizer", f"LLM unavailable ({exc}); using template fallback")
    return {"answer": answer, "trace": trace}


class CalendarAgentGraph:
    def __init__(self, llm: Optional[Chatter] = None, calendar_store: Optional[CalendarStore] = None):
        self.llm = llm or _default_llm()
        self.calendar_store = calendar_store or CalendarStore()
        self.langfuse_handler = _get_langfuse_handler()
        self.app = self._build_graph()

    def _build_graph(self):
        graph = StateGraph(CalendarState)
        graph.add_node("parse_request", lambda s: parse_request_node(s, llm=self.llm))
        graph.add_node("parse_error", parse_error_node)
        graph.add_node("store_error", store_error_node)
        graph.add_node("check_availability", lambda s: check_availability_node(s, calendar_store=self.calendar_store))
        graph.add_node("propose_alternatives", lambda s: propose_alternatives_node(s, calendar_store=self.calendar_store))
        graph.add_node("book_event", lambda s: book_event_node(s, calendar_store=self.calendar_store))
        graph.add_node("list_events", lambda s: list_events_node(s, calendar_store=self.calendar_store))
        graph.add_node("synthesize", lambda s: synthesize_node(s, llm=self.llm))

        graph.set_entry_point("parse_request")
        graph.add_conditional_edges(
            "parse_request",
            route_after_parse,
            {"check_availability": "check_availability", "list_events": "list_events", "parse_error": "parse_error"},
        )
        graph.add_edge("parse_error", END)
        graph.add_edge("store_error", END)
        graph.add_conditional_edges(
            "check_availability",
            route_after_availability,
            {
                "book_event": "book_event",
                "propose_alternatives": "propose_alternatives",
                "synthesize": "synthesize",
                "store_error": "store_error",
            },
        )
        graph.add_conditional_edges(
            "propose_alternatives", route_after_store_op, {"synthesize": "synthesize", "store_error": "store_error"}
        )
        graph.add_conditional_edges(
            "book_event", route_after_store_op, {"synthesize": "synthesize", "store_error": "store_error"}
        )
        graph.add_conditional_edges(
            "list_events", route_after_store_op, {"synthesize": "synthesize", "store_error": "store_error"}
        )
        graph.add_edge("synthesize", END)
        return graph.compile()

    def handle(self, request: str, today: Optional[str] = None) -> SimpleNamespace:
        today = today or _date.today().isoformat()
        with _traced_invocation(
            self.langfuse_handler, "CalendarAgentGraph", ["calendar"], {"request": request, "today": today}
        ) as (config, set_answer):
            final_state = self.app.invoke({"request": request, "today": today, "trace": []}, config=config)
            set_answer(final_state.get("answer"))
        return SimpleNamespace(**{"status": STATUS_OK, **final_state})


if __name__ == "__main__":
    agent = CalendarAgentGraph()
    result = agent.handle("book a 30 minute meeting with Jane next Tuesday at 2pm")
    print("\n".join(result.trace))
    print("\n--- ANSWER ---\n")
    print(result.answer)
