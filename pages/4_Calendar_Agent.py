#!/usr/bin/env python3
"""Streamlit page for the Calendar agent — a fourth, independent domain
agent (local-simulation calendar, scheduling-assistant capability — see
.claude/skills/edit-calendar-agent). Auto-discovered by Streamlit's
multipage convention; app_ui.py needs no changes for this to appear.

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

# Same st.secrets -> os.environ bridge as every other page — see
# app_ui.py and CLAUDE.md's "Future deployment".
try:
    for _key in ("GROQ_API_KEY", "AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_REGION"):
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


st.title("📅 Calendar Agent")
st.caption(
    "A local-simulation calendar (no real calendar connected) — ask it "
    "to book a meeting, check availability, or list what's on a given "
    "day. It parses the request, checks the local calendar, and either "
    "books the slot, suggests free alternatives on conflict, or lists "
    "events."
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

agent = _load_agent(use_bedrock)

request = st.text_input(
    "What would you like to do?",
    placeholder="e.g. book a 30 minute meeting with Jane next Tuesday at 2pm",
)

if st.button("Ask Calendar Agent", type="primary"):
    if not request:
        st.warning("Enter a request first.")
    else:
        with st.spinner("Parsing request, checking the calendar, synthesizing…"):
            result = agent.handle(request)

        st.write(result.answer)
        with st.expander("Show reasoning trace"):
            st.code("\n".join(result.trace), language=None)

st.divider()
st.subheader("Today's events")
today_events = CalendarStore().list_events(date.today().isoformat())
if today_events:
    for event in today_events:
        st.write(f"**{event['start_time']}–{event['end_time']}** {event['title']}")
else:
    st.caption("No events stored for today in the local calendar.")
