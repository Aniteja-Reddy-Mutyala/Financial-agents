#!/usr/bin/env python3
"""Streamlit page for the Notification/Escalation agent — a seventh,
independent domain agent (local-simulation notification log, send/
acknowledge/search/list capability — see
.claude/skills/edit-notification-agent). Auto-discovered by Streamlit's
multipage convention; app_ui.py needs no changes for this to appear.

Chat-style interface mirroring pages/6_Case_Agent.py (chat bubbles, turn
history, example questions, "Clear conversation") — a UI-only choice:
each turn still calls NotificationAgentGraph.handle() independently and
gets no context from earlier turns, since this project has no LangGraph
checkpointer/memory wired in for any agent yet (see CLAUDE.md's "Target
end product" — don't add real cross-turn memory here as a side effect of
this page's UI).

Presentation layer only — all business logic stays in
src/notification_agent.py/src/notification_store.py. See the
edit-notification-agent skill before changing this file.
"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import streamlit as st  # noqa: E402

from groq_llm import GroqSummarizer  # noqa: E402
from ui_text import escape_dollars  # noqa: E402
from notification_agent import NotificationAgentGraph  # noqa: E402
from notification_store import NotificationStore  # noqa: E402

# Same st.secrets -> os.environ bridge as every other page — see
# app_ui.py and CLAUDE.md's "Future deployment".
try:
    for _key in ("GROQ_API_KEY", "ANTHROPIC_API_KEY", "AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_REGION"):
        if _key in st.secrets:
            os.environ.setdefault(_key, st.secrets[_key])
except st.errors.StreamlitSecretNotFoundError:
    pass

st.set_page_config(page_title="Notification Agent", page_icon="🔔", layout="centered")


@st.cache_resource(show_spinner="Loading Notification agent…")
def _load_agent(use_bedrock: bool) -> NotificationAgentGraph:
    # Same interchangeable-provider design as the other agent pages —
    # off = GroqSummarizer, falls back to a templated draft (not a
    # crash) if GROQ_API_KEY is missing or the call fails.
    llm = None if use_bedrock else GroqSummarizer()
    return NotificationAgentGraph(llm=llm)


EXAMPLE_QUERIES = [
    "Notify the compliance officer about the structuring pattern on case 1, it's urgent",
    "Send a low priority heads-up to the compliance analyst about a missing HIPAA access log",
    "List unacknowledged notifications",
]

st.title("🔔 Notification Agent")
st.caption(
    "A local-simulation compliance notification/escalation log (nothing "
    "is delivered to a real person) — ask it to notify a compliance "
    "officer about a flagged item, acknowledge a notification, search, "
    "or list them. With no recipient named, it routes by severity: low → "
    "Compliance Analyst, medium → Compliance Manager, high → Chief "
    "Compliance Officer. Each message is handled independently — like "
    "the other per-agent pages, this page has no memory of earlier turns "
    "in the conversation (see CLAUDE.md's \"Target end product\")."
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
            "call fails, so this never crashes. Either way, acting on "
            "the local notification log itself makes no AWS/Groq call."
        ),
    )
    st.caption("⚠️ Up to 2 LLM calls (request parsing + synthesis) per request.")
    st.divider()
    st.caption(
        "Known limitation: this is a local JSON-file-backed notification "
        "log, not a real paging/email system — notifications sent here "
        "only exist within this demo."
    )

    st.divider()
    if st.button("Clear conversation"):
        st.session_state.notification_history = []
        st.rerun()

agent = _load_agent(use_bedrock)

if "notification_history" not in st.session_state:
    st.session_state.notification_history = []

if not st.session_state.notification_history:
    st.markdown("**Try an example request:**")
    for q in EXAMPLE_QUERIES:
        if st.button(q, key=f"example::{q}", use_container_width=True):
            st.session_state.pending_notification_request = q
            st.rerun()

for turn in st.session_state.notification_history:
    with st.chat_message("user"):
        st.write(escape_dollars(turn["request"]))
    with st.chat_message("assistant"):
        st.write(escape_dollars(turn["answer"]))
        with st.expander("Show reasoning trace"):
            st.code("\n".join(turn["trace"]), language=None)

pending = st.session_state.pop("pending_notification_request", None)
typed = st.chat_input("What would you like to do? (e.g. notify the CCO about the structuring pattern on case 1)")
request = pending or typed

if request:
    with st.chat_message("user"):
        st.write(escape_dollars(request))
    with st.chat_message("assistant"):
        with st.spinner("Parsing request, updating the notification log, synthesizing…"):
            result = agent.handle(request)
        st.write(escape_dollars(result.answer))
        with st.expander("Show reasoning trace"):
            st.code("\n".join(result.trace), language=None)

    st.session_state.notification_history.append(
        {"request": request, "answer": result.answer, "trace": result.trace}
    )
    st.rerun()

st.divider()
st.subheader("Unacknowledged notifications")
pending_notifications = NotificationStore().list_notifications("sent")
if pending_notifications:
    for n in pending_notifications:
        st.write(escape_dollars(f"**#{n['id']} {n['subject']}** — to {n['recipient']}, {n['severity']} severity ({n['created']})"))
else:
    st.caption("No unacknowledged notifications in the local log.")
