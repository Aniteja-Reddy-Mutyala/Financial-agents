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

    parse_request --[intent=schedule, free]--------> book_event -----> synthesize --> END
    parse_request --[intent=schedule, conflict]----> propose_alternatives --> synthesize --> END
    parse_request --[intent=check_availability]-----> check_availability --[free]--------> synthesize --> END
                                                                           --[conflict]----> propose_alternatives --> synthesize --> END
    parse_request --[intent=list_events]------------> list_events ----> synthesize --> END
    parse_request --[parse failed / unknown intent]--> parse_error ---> END

Deliberately does NOT share agents.py's/research_agent.py's state or
node functions, but DOES share agent_common.py's default_llm()/
log_step()/Langfuse helpers (as `_default_llm`/`_log`/etc. here, same
names every other agent uses), and the `.chat()` method
BedrockSummarizer/GroqSummarizer already expose for the Research agent
— no new LLM method needed.
"""
import json
from datetime import date as _date
from datetime import datetime, timedelta
from types import SimpleNamespace
from typing import List, Optional, TypedDict, Union

from langgraph.graph import END, StateGraph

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
from calendar_store import CalendarStore
from groq_llm import GroqSummarizer, GroqUnavailable

Chatter = Union[BedrockSummarizer, GroqSummarizer]
ChatterUnavailable = (BedrockUnavailable, GroqUnavailable)

VALID_INTENTS = {"schedule", "check_availability", "list_events"}


class CalendarState(TypedDict, total=False):
    request: str
    today: str
    parsed: dict
    result: dict
    answer: str
    trace: List[str]


# --- Node functions ---------------------------------------------------------


def _add_minutes(hhmm: str, minutes: int) -> str:
    return (datetime.strptime(hhmm, "%H:%M") + timedelta(minutes=minutes)).strftime("%H:%M")


def parse_request_node(state: CalendarState, *, llm: Chatter) -> dict:
    try:
        raw = llm.chat(PARSE_REQUEST_SYSTEM_PROMPT, build_parse_request_message(state["request"], state["today"]))
        parsed = json.loads(raw)
        if parsed.get("intent") not in VALID_INTENTS or not parsed.get("date"):
            raise ValueError(f"malformed parse result: {parsed!r}")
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

    parsed.setdefault("start_time", "")
    parsed.setdefault("duration_minutes", 30 if parsed["intent"] == "schedule" else 0)
    parsed.setdefault("title", "")
    parsed.setdefault("attendees", [])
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
    answer = (
        "I couldn't understand that calendar request well enough to act on it "
        f"(reason: {state['parsed'].get('error', 'unknown')}). Could you "
        "rephrase it with a specific date?"
    )
    trace = _log(state, "CalendarSummarizer", "parse error — static fallback answer")
    return {"answer": answer, "trace": trace}


def check_availability_node(state: CalendarState, *, calendar_store: CalendarStore) -> dict:
    parsed = state["parsed"]
    date, duration = parsed["date"], parsed.get("duration_minutes") or 30
    start_time = parsed.get("start_time") or ""

    if not start_time:
        # No specific time named — report the day's free slots rather
        # than checking one exact slot for a conflict.
        slots = calendar_store.suggest_slots(date, duration)
        result = {"date": date, "duration_minutes": duration, "free": bool(slots), "suggested_slots": slots}
        trace = _log(state, "CalendarVerifier", f"no specific time given — {len(slots)} free slot(s) found")
        return {"result": result, "trace": trace}

    end_time = _add_minutes(start_time, duration)
    conflict = calendar_store.find_conflict(date, start_time, end_time)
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
    if not state["result"]["free"]:
        return "propose_alternatives"
    return "book_event" if state["parsed"]["intent"] == "schedule" else "synthesize"


def propose_alternatives_node(state: CalendarState, *, calendar_store: CalendarStore) -> dict:
    result = dict(state["result"])
    if "suggested_slots" not in result:
        result["suggested_slots"] = calendar_store.suggest_slots(result["date"], result["duration_minutes"])
    trace = _log(state, "CalendarPlanner", f"proposed alternatives: {result['suggested_slots']}")
    return {"result": result, "trace": trace}


def book_event_node(state: CalendarState, *, calendar_store: CalendarStore) -> dict:
    parsed, result = state["parsed"], state["result"]
    event = calendar_store.create_event(
        parsed["date"], result["start_time"], result["end_time"], parsed["title"], parsed.get("attendees")
    )
    trace = _log(state, "CalendarSummarizer", f"booked event: {event}")
    return {"result": {**result, "booked_event": event}, "trace": trace}


def list_events_node(state: CalendarState, *, calendar_store: CalendarStore) -> dict:
    parsed = state["parsed"]
    events = calendar_store.list_events(parsed["date"])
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
        graph.add_conditional_edges(
            "check_availability",
            route_after_availability,
            {"book_event": "book_event", "propose_alternatives": "propose_alternatives", "synthesize": "synthesize"},
        )
        graph.add_edge("propose_alternatives", "synthesize")
        graph.add_edge("book_event", "synthesize")
        graph.add_edge("list_events", "synthesize")
        graph.add_edge("synthesize", END)
        return graph.compile()

    def handle(self, request: str, today: Optional[str] = None) -> SimpleNamespace:
        today = today or _date.today().isoformat()
        with _traced_invocation(
            self.langfuse_handler, "CalendarAgentGraph", ["calendar"], {"request": request, "today": today}
        ) as (config, set_answer):
            final_state = self.app.invoke({"request": request, "today": today, "trace": []}, config=config)
            set_answer(final_state.get("answer"))
        return SimpleNamespace(**final_state)


if __name__ == "__main__":
    agent = CalendarAgentGraph()
    result = agent.handle("book a 30 minute meeting with Jane next Tuesday at 2pm")
    print("\n".join(result.trace))
    print("\n--- ANSWER ---\n")
    print(result.answer)
