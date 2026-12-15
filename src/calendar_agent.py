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
import difflib
import json
import re
from datetime import date as _date
from datetime import datetime, timedelta
from types import SimpleNamespace
from typing import List, Optional, TypedDict, Union

from langgraph.graph import END, StateGraph

from agent_common import STATUS_FAILED, STATUS_OK, quote_in
from claim_guards import calendar_answer_matches_result, fix_event_count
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
from calendar_store import DEFAULT_BUSINESS_HOURS, CalendarStore, CalendarStoreError
from groq_llm import GroqSummarizer, GroqUnavailable
from openai_llm import OpenAISummarizer, OpenAIUnavailable
from anthropic_llm import AnthropicSummarizer, AnthropicUnavailable

Chatter = Union[BedrockSummarizer, GroqSummarizer, OpenAISummarizer, AnthropicSummarizer]
ChatterUnavailable = (BedrockUnavailable, GroqUnavailable, OpenAIUnavailable, AnthropicUnavailable)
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
_MONTHS = {
    "january": 1, "jan": 1, "february": 2, "feb": 2, "march": 3, "mar": 3, "april": 4, "apr": 4,
    "may": 5, "june": 6, "jun": 6, "july": 7, "jul": 7, "august": 8, "aug": 8,
    "september": 9, "sept": 9, "sep": 9, "october": 10, "oct": 10, "november": 11, "nov": 11,
    "december": 12, "dec": 12,
}
_MONTH_ALT = "|".join(sorted(_MONTHS, key=len, reverse=True))
_WD_ALT = "|".join(list(_WEEKDAYS) + ["mon", "tues?", "wed", "thu(?:rs?)?", "fri", "sat", "sun"])
# Optional weekday + month/day ("monday december 7", "dec 7th", "7 december",
# "monday, december 7, 2026"). Commas/periods/ordinal suffixes are stripped first.
_MONTH_DAY_RE = re.compile(
    r"(?:(?P<wd>" + _WD_ALT + r")\s+)?(?:the\s+)?"
    r"(?:(?P<m1>" + _MONTH_ALT + r")\s+(?P<d1>\d{1,2})|(?P<d2>\d{1,2})\s+(?:of\s+)?(?P<m2>" + _MONTH_ALT + r"))"
    r"(?:\s+(?P<y>\d{4}))?"
)
# A month-day this far in the past is read as next year's ("January 5" said in December).
_MONTH_DAY_ROLLOVER_DAYS = 90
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
# A time-of-day word in the request becomes a search window in code (#120): the
# model is never asked for it, and a word the request doesn't contain gives none.
_DAY_WINDOWS = (
    (re.compile(r"\b(?:mornings?|morn)\b", re.I), ("09:00", "12:00")),
    (re.compile(r"\b(?:af?te?r?n[o0]{2}ns?|aftrnoon|afternon|aftn)\b", re.I), ("12:00", "17:00")),
    (re.compile(r"\b(?:evenings?|eve)\b", re.I), ("17:00", "20:00")),
)


def extract_day_window(request: str):
    """("HH:MM", "HH:MM") for the one morning/afternoon/evening word the user
    wrote, else None (none named, or two different ones -- ambiguous)."""
    found = {w for rx, w in _DAY_WINDOWS if rx.search(request or "")}
    return found.pop() if len(found) == 1 else None


# Typed `time_window` parse field (#120): {"evidence": <words copied from the
# request>, "window": morning|afternoon|evening|none}, evidence first. Code keeps
# the window only if the evidence really is in the request and itself holds a
# word for that window; the regex above stays as a backstop for a missed field.
WINDOW_HOURS = {"morning": ("09:00", "12:00"), "afternoon": ("12:00", "17:00"), "evening": ("17:00", "20:00")}
_WINDOW_WORDS = {"morning": "morning", "afternoon": "afternoon", "evening": "evening", "morn": "morning", "eve": "evening", "tonight": "evening"}
_WINDOW_PHRASE_RE = re.compile(r"\bafter\s+lunch\b", re.I)  # means afternoon, no morning/afternoon/evening word in it


def _windows_in(text: str) -> set:
    """Window names the text has a word (or a close typo) for."""
    found = set()
    for tok in re.findall(r"[a-z0-9]+", str(text or "").lower()):
        if tok in _WINDOW_WORDS:
            found.add(_WINDOW_WORDS[tok])
        elif len(tok) >= 5 and tok not in ("evenly", "mourning"):
            near = difflib.get_close_matches(tok.rstrip("s"), ("morning", "afternoon", "evening"), n=1, cutoff=0.82)
            if near:
                found.add(near[0])
    if _WINDOW_PHRASE_RE.search(str(text or "")):
        found.add("afternoon")
    return found


def validate_time_window(field, request: str):
    """("HH:MM", "HH:MM") for a trustworthy `time_window` field, else None. The
    quote must be in the request, name the same window the model chose, and the
    request must not name a second window (ambiguous). Never raises."""
    if not isinstance(field, dict):
        return None
    evidence, window = field.get("evidence"), str(field.get("window") or "").strip().lower()
    if window not in WINDOW_HOURS or not isinstance(evidence, str) or not quote_in(evidence, request):
        return None
    if _windows_in(evidence) != {window} or len(_windows_in(request)) != 1:
        return None
    return WINDOW_HOURS[window]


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

    md = _resolve_month_day(phrase, today_date)
    if md:
        return md

    raise ValueError(f"can't resolve date phrase {phrase!r} against today={today!r}")


def _resolve_month_day(phrase: str, today_date: _date) -> Optional[str]:
    """"monday december 7" / "dec 7th" / "7 december" -> ISO date, else None
    (not this shape). A weekday that disagrees with the month/day (e.g.
    "tuesday december 7" in 2026, where Dec 7 is a Monday) raises ValueError
    rather than guessing which of the two the user meant."""
    cleaned = re.sub(r"(?<=\d)(?:st|nd|rd|th)\b", "", re.sub(r"[,.]", " ", phrase))
    m = _MONTH_DAY_RE.fullmatch(" ".join(cleaned.split()))
    if not m:
        return None
    month = _MONTHS[m.group("m1") or m.group("m2")]
    day = int(m.group("d1") or m.group("d2"))
    explicit_year = int(m.group("y")) if m.group("y") else None
    try:
        d = _date(explicit_year or today_date.year, month, day)
        if explicit_year is None and (today_date - d).days > _MONTH_DAY_ROLLOVER_DAYS:
            d = _date(today_date.year + 1, month, day)
    except ValueError:
        raise ValueError(f"invalid calendar date in phrase {phrase!r}")
    wd = m.group("wd")
    if wd:
        wd = _DATE_ALIASES.get(wd, wd)
        if _WEEKDAYS.index(wd) != d.weekday():
            raise ValueError(f"{phrase!r}: {d.isoformat()} is a {_WEEKDAYS[d.weekday()]}, not a {wd}")
    return d.isoformat()


_WEEK_PHRASE_RE = re.compile(r"(?:(this|current|the|next|coming|following)\s+)?week")


def week_dates(which: str, today: str) -> List[str]:
    """Monday..Sunday ISO dates of this week (the one containing `today`) or
    next week, computed in code (#65). "this week" includes days already past:
    a listing of the whole week, Monday to Sunday."""
    today_date = datetime.strptime(today, "%Y-%m-%d").date()
    monday = today_date - timedelta(days=today_date.weekday())
    if which in ("next", "coming", "following"):
        monday += timedelta(days=7)
    return [(monday + timedelta(days=i)).isoformat() for i in range(7)]


def resolve_date_phrases(phrase: str, today: str) -> List[str]:
    """Like resolve_date_phrase but accepts a list ("thursday and friday",
    "mon, wed"), returning de-duplicated ISO dates in order. Common
    abbreviations (tmrw, thurs, ...) are normalised first. Any one
    unresolvable part raises ValueError."""
    lowered = phrase.strip().lower()
    week = _WEEK_PHRASE_RE.fullmatch(lowered)
    if week:
        return week_dates(week.group(1) or "this", today)
    if re.search(r"\b(?:" + _MONTH_ALT + r")\b", lowered):
        # "monday, december 7" must not be split on its comma into two dates.
        try:
            return [resolve_date_phrase(lowered, today)]
        except ValueError as exc:
            if "is a " in str(exc) or "invalid calendar date" in str(exc):
                raise  # a real month-day that is wrong; don't retry as a list
    parts = [p for p in _DATE_LIST_SPLIT_RE.split(lowered) if p]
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


_NUM_WORDS = {
    "a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4, "half": 0.5,
    "quarter": 0.25,
}
_DURATION_RE = re.compile(
    r"\b(?P<n>\d+(?:\.\d+)?|a|an|one|two|three|four|half(?:\s+an?)?|quarter(?:\s+of\s+an?)?)"
    r"[\s-]*(?P<u>hours?|hrs?|minutes?|mins?)\b",
    re.I,
)


def extract_duration_minutes(request: str) -> Optional[int]:
    """The duration the user literally stated ("30 min", "one hour", "1.5
    hours", "half an hour"), computed in code; None when absent, zero, or
    when the request states two different durations (ambiguous -- leave it
    to the LLM's value). The LLM misread these (issue #47: "30 min" booked
    as 60, "one hour" checked as 30)."""
    found = set()
    for m in _DURATION_RE.finditer(request):
        n = m.group("n").lower()
        key = n.split()[0]
        value = float(n) if re.fullmatch(r"\d+(?:\.\d+)?", n) else _NUM_WORDS.get(key)
        if value is None:
            continue
        minutes = round(value * (60 if m.group("u").lower().startswith("h") else 1))
        if minutes > 0:
            found.add(minutes)
    return found.pop() if len(found) == 1 else None


# An end time the user literally gave: "3pm to 4pm", "3-4:30", "until 5pm".
_END_TIME_RE = re.compile(
    r"\b\d{1,2}(?::\d{2})?\s*(?:am|pm)?\s*(?:to|until|till|-|–)\s*\d{1,2}(?::\d{2})?\s*(?:am|pm)?\b"
    r"|\b(?:until|till|ending at|ends at)\s+\d{1,2}",
    re.I,
)

# "check whether I'm free ... and if so schedule/book ..." is a conditional
# booking, not a bare availability check.
_BOOK_VERB_RE = re.compile(r"\b(?:schedule|book|set up|put (?:it|that|this) on)\b", re.I)
_CONDITIONAL_RE = re.compile(
    r"\bif\s+(?:so|yes|not busy|that works|(?:i'?m|i am|it'?s|it is|that'?s|that is|im)\s+(?:free|available|open))\b"
    r"|\bif\s+(?:free|available|open)\b|\band\s+then\b|\bthen\s+(?:schedule|book)\b",
    re.I,
)
_PRONOUN_TITLE_RE = re.compile(r"\b(?:it|this|that|them)\b", re.I)
_CASE_REF_RE = re.compile(r"\bcase\s*(?:#|no\.?\s*|number\s*)?(\d+)\b", re.I)


def _fix_pronoun_title(title: str, request: str, attendees: list) -> str:
    """A title with a dangling pronoun ("meeting to review it with Jane")
    is resolved to the one case number in the request if there is exactly
    one, else replaced by a generic title; never left unresolved."""
    if not title or not _PRONOUN_TITLE_RE.search(title):
        return title
    cases = set(_CASE_REF_RE.findall(request))
    if len(cases) == 1:
        ref = f"case {cases.pop()}"
        return _PRONOUN_TITLE_RE.sub(ref, title, count=1)
    names = [str(a) for a in attendees if a]
    return f"Meeting with {names[0]}" if names else "Meeting"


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
    context: str  # the one earlier chat turn, plain text (#30); "" when none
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


def _load_json_object(raw: str) -> dict:
    """The model's reply as a dict. Tolerates a ```json fence or a sentence around
    the object (a weaker model's habit); anything else raises ValueError."""
    text = str(raw or "").strip()
    try:
        obj = json.loads(text)
    except json.JSONDecodeError:
        start, end = text.find("{"), text.rfind("}")
        if start < 0 or end <= start:
            raise
        obj = json.loads(text[start:end + 1])
    if not isinstance(obj, dict):
        raise ValueError(f"parse result is not an object: {obj!r}")
    return obj


_REQUEST_DATE_WORD_RE = re.compile(r"\b(?:today|tomorrow|tmrw|tmr|tomorow|2morrow|" + "|".join(_WEEKDAYS) + r"|mon|tues?|wed|thu(?:rs?)?|fri|sat|sun)\b", re.I)


def _request_date_words(request: str) -> str:
    """Plain relative-day words the user wrote ("tomorrow", "fri"), joined for
    resolve_date_phrases; "" when none, or when a month/number date is present
    (that needs the model's phrase, not a guess)."""
    if re.search(r"\b(?:" + _MONTH_ALT + r")\b|\d{4}-\d{2}-\d{2}|\b\d{1,2}(?:st|nd|rd|th)\b", request or "", re.I):
        return ""
    words = []
    for m in _REQUEST_DATE_WORD_RE.finditer(request or ""):
        w = m.group(0).lower()
        if w not in words:
            words.append(w)
    return " and ".join(words)


def _resolve_dates_lenient(phrase: str, request: str, today: str) -> List[str]:
    """resolve_date_phrases, but a phrase that only fails because the model put a
    time-of-day word in it ("tomorrow afternoon") is retried without those words,
    and a missing/unresolvable phrase falls back to the day words in the request.
    A real wrong date ("tuesday december 7") still raises."""
    try:
        return resolve_date_phrases(phrase, today)
    except ValueError as exc:
        if "is a " in str(exc) or "invalid calendar date" in str(exc):
            raise
        first = exc
    stripped = " ".join(t for t in str(phrase).split() if not _windows_in(t) and t.lower() not in ("in", "the", "at", "during", "this"))
    for candidate in (stripped, _request_date_words(request)):
        if candidate and candidate != phrase:
            try:
                return resolve_date_phrases(candidate, today)
            except ValueError:
                continue
    raise first


def parse_request_node(state: CalendarState, *, llm: Chatter) -> dict:
    if _UNSUPPORTED_ACTION_RE.search(state["request"]):
        # Deterministic guard before any LLM call: the local store can't
        # cancel/move events, so never let this fall through to a
        # misleading mis-parse ("from X to Y" read as a time range).
        return _unsupported(state, "unsupported_action", "cancelling or rescheduling is not supported")
    try:
        context = state.get("context") or ""
        raw = llm.chat(PARSE_REQUEST_SYSTEM_PROMPT, build_parse_request_message(state["request"], state["today"], context))
        parsed = _load_json_object(raw)
        time_window = parsed.pop("time_window", None)
        if parsed.get("intent") in ("cancel", "reschedule", "modify"):
            return _unsupported(state, "unsupported_action", "cancelling or rescheduling is not supported")
        if parsed.get("intent") not in VALID_INTENTS or not (parsed.get("date_phrase") or _request_date_words(state["request"])):
            raise ValueError(f"malformed parse result: {parsed!r}")
        # The LLM only extracts the date phrase verbatim — resolving it
        # against today's real date happens here, in code, not inside
        # the model's own (measured-unreliable) date arithmetic.
        phrase = parsed.pop("date_phrase", "") or ""
        earlier, existing = parsed.pop("earlier_date", ""), parsed.pop("existing_event", "")
        if quote_in(earlier, context) and not quote_in(phrase, state["request"]):
            # #30: "the second meeting" names no day; the day was in the turn before.
            # Trusted only when those words really are in that turn.
            phrase = earlier
        if _WEEK_PHRASE_RE.fullmatch(str(phrase).strip().lower()) and "week" not in state["request"].lower():
            raise ValueError(f"date phrase {phrase!r} is not supported by the request")
        dates = _resolve_dates_lenient(phrase, state["request"], state["today"])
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
    except (BedrockUnavailable, GroqUnavailable, OpenAIUnavailable, AnthropicUnavailable, ValueError, json.JSONDecodeError) as exc:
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
    stated = extract_duration_minutes(state["request"])
    if stated is not None and not _END_TIME_RE.search(state["request"]):
        # The user stated a duration and gave no end time: the stated value
        # wins over the model's. A model-invented end_time that disagrees
        # (issue #47: "30 min ... 3pm" -> end 16:00) is discarded so it can't
        # re-derive the duration below; an agreeing one is left alone.
        parsed["duration_minutes"] = stated
        if parsed["start_time"] and parsed["end_time"]:
            if _minutes(parsed["end_time"]) - _minutes(parsed["start_time"]) != stated:
                parsed["end_time"] = ""
    elif stated is not None and not parsed["end_time"]:
        parsed["duration_minutes"] = stated
    if (
        parsed["intent"] == "check_availability"
        and parsed["start_time"]
        and _BOOK_VERB_RE.search(state["request"])
        and _CONDITIONAL_RE.search(state["request"])
    ):
        # "check if I'm free ... and if so book it": the booking half is
        # in the request; route_after_availability books only when free.
        parsed["intent"] = "schedule"
    if parsed["intent"] == "schedule":
        parsed["title"] = _fix_pronoun_title(parsed["title"], state["request"], parsed["attendees"])
        parsed["title"] = _with_topic(parsed["title"], state["request"])

    if (
        parsed["intent"] == "check_availability"
        and not parsed["start_time"]
        and (_LIST_PHRASE_RE.search(state["request"]) or quote_in(existing, state["request"]))
        and not _AVAILABILITY_PHRASE_RE.search(state["request"])
    ):
        # #30: a question about a meeting already on the calendar ("who is the
        # second meeting with") is not an availability check, whatever the parse said.
        parsed["intent"] = "list_events"

    problem = None
    window = validate_time_window(time_window, state["request"]) or extract_day_window(state["request"])
    if window and parsed["intent"] == "check_availability" and not parsed["start_time"]:
        parsed["window"] = list(window)
    multi_free_ok = parsed["intent"] == "check_availability" and not parsed["start_time"]
    if "dates" in parsed and parsed["intent"] != "list_events" and not multi_free_ok:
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


def _day_availability(store: CalendarStore, date: str, duration: int, window) -> dict:
    """Free slots (inside `window` when given, else business hours) and the
    day's events that overlap that window, all computed from the store."""
    lo, hi = window or DEFAULT_BUSINESS_HOURS
    slots = store.suggest_slots(date, duration, business_hours=(lo, hi))
    busy = [e for e in store.list_events(date) if _minutes(e["start_time"]) < _minutes(hi) and _minutes(lo) < _minutes(e["end_time"])]
    day = {"date": date, "free": bool(slots), "suggested_slots": slots, "busy_events": busy}
    if window:
        day["window"] = f"{lo}-{hi}"
    return day


def check_availability_node(state: CalendarState, *, calendar_store: CalendarStore) -> dict:
    parsed = state["parsed"]
    date, duration = parsed["date"], parsed.get("duration_minutes") or 30
    start_time = parsed.get("start_time") or ""

    try:
        if not start_time:
            # No specific time named — report the day's free slots (inside the
            # requested morning/afternoon/evening window, if any) plus the
            # day's busy events, so a reply can't say "nothing scheduled".
            window = tuple(parsed["window"]) if parsed.get("window") else None
            days = [_day_availability(calendar_store, d, duration, window) for d in parsed.get("dates") or [date]]
            if len(days) > 1:
                trace = _log(state, "CalendarVerifier", f"no specific time given — {len(days)} days checked")
                return {"result": {"date": date, "duration_minutes": duration, "days": days}, "trace": trace}
            result = {"duration_minutes": duration, **days[0]}
            trace = _log(state, "CalendarVerifier", f"no specific time given — {len(result['suggested_slots'])} free slot(s) found")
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
    if "days" in state["result"]:
        return "synthesize"  # several days, no time: report each day as is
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


def _availability_lines(day: dict) -> list:
    when = f" ({day['window']})" if day.get("window") else ""
    lines = []
    if day.get("busy_events"):
        busy = ", ".join(f"{e['start_time']}-{e['end_time']} {e['title']}" for e in day["busy_events"])
        lines.append(f"Busy on {day['date']}{when}: {busy}.")
    if day.get("suggested_slots"):
        lines.append(f"Free slots on {day['date']}{when}: " + ", ".join(day["suggested_slots"]))
    else:
        lines.append(f"No free slots on {day['date']}{when}.")
    return lines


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
            if "events" not in day:
                lines.extend(_availability_lines(day))
            elif not day["events"]:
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
            lines.extend(_availability_lines(result))
        else:
            lines.append(f"You're free on {result['date']} at {result.get('start_time', '')}.")
    else:
        lines.append("Nothing to report.")
    lines.append("(Local demo calendar — not connected to a real calendar.)")
    return "\n".join(lines)


def _time_forms(hhmm: str) -> list:
    """Regexes for one clock time as a reply might write it: 15:00, 3pm, 3:00 pm, 3:45pm."""
    h, m = (int(x) for x in hhmm.split(":"))
    h12 = h % 12 or 12
    twelve = rf"{h12}:{m:02d}\s*[ap]\.?m" if m else rf"{h12}(?::00)?\s*[ap]\.?m"
    return [re.escape(f"{h:02d}:{m:02d}"), twelve]


def _mentions_event(answer: str, event: dict) -> bool:
    text = (answer or "").casefold()
    if str(event.get("title", "")).casefold() in text and event.get("title"):
        return True
    return any(re.search(r"(?<![\d:])" + f + r"(?!\d)", text) for f in _time_forms(event["start_time"]))


def _omits_busy_events(answer: str, result: dict) -> bool:
    """True when the store lists busy events and the reply does not mention every
    one of them (by title or start time) -- #120. A comparison with the store, so
    it holds however the model words a denial ("wide open", "nothing on")."""
    days = result.get("days") or [result]
    busy = [e for d in days if isinstance(d, dict) for e in d.get("busy_events") or []]
    return any(not _mentions_event(answer, e) for e in busy)


def synthesize_node(state: CalendarState, *, llm: Chatter) -> dict:
    try:
        answer = llm.chat(CALENDAR_SYNTHESIS_SYSTEM_PROMPT, build_synthesis_message(state["parsed"], state["result"], state["request"]))
        trace = _log(state, "CalendarSummarizer", f"generated via {llm.model_id}")
        if not calendar_answer_matches_result(answer, state["result"], json.dumps(state.get("parsed", {}), default=str)):
            # Code guarantee (#48): a reply contradicting the store outcome is replaced by the template.
            answer = _template_draft(state)
            trace = _log({"trace": trace}, "CalendarSummarizer", "reply contradicted the booking result; used template")
        elif _omits_busy_events(answer, state["result"]):
            answer = _template_draft(state)
            trace = _log({"trace": trace}, "CalendarSummarizer", "reply left out a busy event from the store; used template")
        elif isinstance(state["result"].get("events"), list) and "booked_event" not in state["result"]:
            answer = fix_event_count(answer, len(state["result"]["events"]))  # #66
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

    def handle(self, request: str, today: Optional[str] = None, context: str = "") -> SimpleNamespace:
        """`context` is the one earlier chat turn as plain text (#30), used only
        to resolve what a follow-up refers to; nothing is stored."""
        today = today or _date.today().isoformat()
        with _traced_invocation(
            self.langfuse_handler, "CalendarAgentGraph", ["calendar"], {"request": request, "today": today}
        ) as (config, set_answer):
            final_state = self.app.invoke({"request": request, "today": today, "context": context or "", "trace": []}, config=config)
            set_answer(final_state.get("answer"))
        return SimpleNamespace(**{"status": STATUS_OK, **final_state})


if __name__ == "__main__":
    agent = CalendarAgentGraph()
    result = agent.handle("book a 30 minute meeting with Jane next Tuesday at 2pm")
    print("\n".join(result.trace))
    print("\n--- ANSWER ---\n")
    print(result.answer)
