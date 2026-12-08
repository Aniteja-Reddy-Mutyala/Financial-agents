#!/usr/bin/env python3
"""Streamlit page for the Calendar agent — a fourth, independent domain
agent (local-simulation calendar, scheduling-assistant capability — see
.claude/skills/edit-calendar-agent). Auto-discovered by Streamlit's
multipage convention; app_ui.py needs no changes for this to appear.

Chat-style interface mirroring app_ui.py's main page (chat bubbles,
turn history, example questions, "Clear conversation") — a UI-only
change: each turn still calls CalendarAgentGraph.handle() independently
and gets no context from earlier turns, since this project has no
LangGraph checkpointer/memory wired in for any agent yet (see
CLAUDE.md's "Target end product" — don't add real cross-turn memory
here as a side effect of this page's UI).

Presentation layer only — all business logic stays in
src/calendar_agent.py/src/calendar_store.py. See the
edit-calendar-agent skill before changing this file.
"""
import os
import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import streamlit as st  # noqa: E402

from calendar_agent import CalendarAgentGraph  # noqa: E402
from calendar_store import CalendarStore  # noqa: E402
from groq_llm import GroqSummarizer  # noqa: E402
from ui_text import escape_dollars  # noqa: E402

# Same st.secrets -> os.environ bridge as every other page — see
# app_ui.py and CLAUDE.md's "Future deployment".
try:
    for _key in ("GROQ_API_KEY", "ANTHROPIC_API_KEY", "AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_REGION"):
        if _key in st.secrets:
            os.environ.setdefault(_key, st.secrets[_key])
except st.errors.StreamlitSecretNotFoundError:
    pass

st.set_page_config(page_title="Calendar Agent", page_icon="📅", layout="centered")


@st.cache_resource(show_spinner="Loading Calendar agent…")
def _load_agent(use_bedrock: bool) -> CalendarAgentGraph:
    # Same interchangeable-provider design as the other agent pages —
    # off = GroqSummarizer, falls back to a templated draft (not a
    # crash) if GROQ_API_KEY is missing or the call fails.
    llm = None if use_bedrock else GroqSummarizer()
    return CalendarAgentGraph(llm=llm)


EXAMPLE_QUERIES = [
    "Book a 30 minute meeting with Jane next Tuesday at 2pm",
    "Am I free next Tuesday afternoon?",
    "What's on my calendar next week?",
]

st.title("📅 Calendar Agent")
st.caption(
    "A local-simulation calendar (no real calendar connected) — ask it "
    "to book a meeting, check availability, or list what's on a given "
    "day. It parses the request, checks the local calendar, and either "
    "books the slot, suggests free alternatives on conflict, or lists "
    "events. Each message is handled independently — like the other "
    "per-agent pages, this page has no memory of earlier turns in the "
    "conversation (see CLAUDE.md's \"Target end product\")."
)

with st.sidebar:
    st.header("Settings")
    use_bedrock = st.toggle(
        "Use live Bedrock for the final answer",
        value=False,
        help=(
            "On = Amazon Nova Micro parses the request and synthesizes "
            "the reply (2 real, billed AWS calls). Off = Groq's "
            "open-weight model instead (needs GROQ_API_KEY — nothing "
            "auto-loads .env, source it before `streamlit run`); falls "
            "back to a templated draft if that key is missing or the "
            "call fails, so this never crashes. Either way, checking "
            "the local calendar itself makes no AWS/Groq call."
        ),
    )
    st.caption("⚠️ Up to 2 LLM calls (request parsing + synthesis) per request.")
    st.divider()
    st.caption(
        "Known limitation: this is a local JSON-file-backed calendar, "
        "not a connected Google/Outlook calendar — bookings only exist "
        "within this demo."
    )

    st.divider()
    if st.button("Clear conversation"):
        st.session_state.calendar_history = []
        st.rerun()

agent = _load_agent(use_bedrock)

if "calendar_history" not in st.session_state:
    st.session_state.calendar_history = []

if not st.session_state.calendar_history:
    st.markdown("**Try an example request:**")
    for q in EXAMPLE_QUERIES:
        if st.button(q, key=f"example::{q}", use_container_width=True):
            st.session_state.pending_calendar_request = q
            st.rerun()

for turn in st.session_state.calendar_history:
    with st.chat_message("user"):
        st.write(escape_dollars(turn["request"]))
    with st.chat_message("assistant"):
        st.write(escape_dollars(turn["answer"]))
        with st.expander("Show reasoning trace"):
            st.code("\n".join(turn["trace"]), language=None)

pending = st.session_state.pop("pending_calendar_request", None)
typed = st.chat_input("What would you like to do? (e.g. book a 30 minute meeting with Jane next Tuesday at 2pm)")
request = pending or typed

if request:
    with st.chat_message("user"):
        st.write(escape_dollars(request))
    with st.chat_message("assistant"):
        with st.spinner("Parsing request, checking the calendar, synthesizing…"):
            result = agent.handle(request)
        st.write(escape_dollars(result.answer))
        with st.expander("Show reasoning trace"):
            st.code("\n".join(result.trace), language=None)

    st.session_state.calendar_history.append(
        {"request": request, "answer": result.answer, "trace": result.trace}
    )
    st.rerun()

st.divider()
st.subheader("Today's events")
today_events = CalendarStore().list_events(date.today().isoformat())
if today_events:
    for event in today_events:
        st.write(escape_dollars(f"**{event['start_time']}–{event['end_time']}** {event['title']}"))
else:
    st.caption("No events stored for today in the local calendar.")
