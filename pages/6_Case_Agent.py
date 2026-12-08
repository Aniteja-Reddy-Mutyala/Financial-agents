#!/usr/bin/env python3
"""Streamlit page for the Case agent — a sixth, independent domain
agent (local-simulation case tracker, open/update/search/list capability — see
.claude/skills/edit-case-agent). Auto-discovered by Streamlit's
multipage convention; app_ui.py needs no changes for this to appear.

Chat-style interface mirroring app_ui.py's/pages/5_Email_Agent.py's
main pages (chat bubbles, turn history, example questions, "Clear
conversation") — a UI-only choice: each turn still calls
CaseAgentGraph.handle() independently and gets no context from
earlier turns, since this project has no LangGraph checkpointer/memory
wired in for any agent yet (see CLAUDE.md's "Target end product" —
don't add real cross-turn memory here as a side effect of this page's
UI).

Presentation layer only — all business logic stays in
src/case_agent.py/src/case_store.py. See the edit-case-agent skill
before changing this file.
"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import streamlit as st  # noqa: E402

from case_agent import CaseAgentGraph  # noqa: E402
from case_store import CaseStore  # noqa: E402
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

st.set_page_config(page_title="Case Agent", page_icon="🗂️", layout="centered")


@st.cache_resource(show_spinner="Loading Case agent…")
def _load_agent(use_bedrock: bool) -> CaseAgentGraph:
    # Same interchangeable-provider design as the other agent pages —
    # off = GroqSummarizer, falls back to a templated draft (not a
    # crash) if GROQ_API_KEY is missing or the call fails.
    llm = None if use_bedrock else GroqSummarizer()
    return CaseAgentGraph(llm=llm)


EXAMPLE_QUERIES = [
    "Open a high priority BSA case for structuring on account 1234",
    "Escalate case 1 and note it was referred to the compliance officer",
    "List open cases",
]

st.title("🗂️ Case Agent")
st.caption(
    "A local-simulation compliance case tracker (no real case "
    "management system connected) — ask it to open a case, update one's "
    "status/priority/notes, search, or list cases. It parses the "
    "request, acts on the local tracker, and synthesizes a reply. Each "
    "message is handled independently — like the other per-agent "
    "pages, this page has no memory of earlier turns in the "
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
            "call fails, so this never crashes. Either way, acting on "
            "the local case tracker itself makes no AWS/Groq call."
        ),
    )
    st.caption("⚠️ Up to 2 LLM calls (request parsing + synthesis) per request.")
    st.divider()
    st.caption(
        "Known limitation: this is a local JSON-file-backed case "
        "tracker, not a connected real case management system — cases "
        "opened here only exist within this demo."
    )

    st.divider()
    if st.button("Clear conversation"):
        st.session_state.case_history = []
        st.rerun()

agent = _load_agent(use_bedrock)

if "case_history" not in st.session_state:
    st.session_state.case_history = []

if not st.session_state.case_history:
    st.markdown("**Try an example request:**")
    for q in EXAMPLE_QUERIES:
        if st.button(q, key=f"example::{q}", use_container_width=True):
            st.session_state.pending_case_request = q
            st.rerun()

for turn in st.session_state.case_history:
    with st.chat_message("user"):
        st.write(escape_dollars(turn["request"]))
    with st.chat_message("assistant"):
        st.write(escape_dollars(turn["answer"]))
        with st.expander("Show reasoning trace"):
            st.code("\n".join(turn["trace"]), language=None)

pending = st.session_state.pop("pending_case_request", None)
typed = st.chat_input("What would you like to do? (e.g. open a BSA case for structuring on account 1234)")
request = pending or typed

if request:
    with st.chat_message("user"):
        st.write(escape_dollars(request))
    with st.chat_message("assistant"):
        with st.spinner("Parsing request, updating the case tracker, synthesizing…"):
            result = agent.handle(request)
        st.write(escape_dollars(result.answer))
        with st.expander("Show reasoning trace"):
            st.code("\n".join(result.trace), language=None)

    st.session_state.case_history.append(
        {"request": request, "answer": result.answer, "trace": result.trace}
    )
    st.rerun()

st.divider()
st.subheader("Open cases")
open_cases = CaseStore().list_cases("open")
if open_cases:
    for c in open_cases:
        st.write(escape_dollars(f"**#{c['id']} {c['title']}** — {c['domain']}, {c['priority']} priority ({c['updated']})"))
else:
    st.caption("No open cases in the local tracker.")
