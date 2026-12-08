#!/usr/bin/env python3
"""Streamlit page for the Document Review agent — an eighth,
independent domain agent (local-simulation document-review tracker, submit/
sign-off/search/list capability — see
.claude/skills/edit-document-agent). Auto-discovered by Streamlit's
multipage convention; app_ui.py needs no changes for this to appear.

Chat-style interface mirroring pages/6_Case_Agent.py (chat bubbles, turn
history, example questions, "Clear conversation") — a UI-only choice:
each turn still calls DocumentAgentGraph.handle() independently and
gets no context from earlier turns, since this project has no LangGraph
checkpointer/memory wired in for any agent yet (see CLAUDE.md's "Target
end product" — don't add real cross-turn memory here as a side effect of
this page's UI).

Presentation layer only — all business logic stays in
src/document_agent.py/src/document_store.py. See the
edit-document-agent skill before changing this file.
"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import streamlit as st  # noqa: E402

from groq_llm import GroqSummarizer  # noqa: E402
from ui_text import escape_dollars  # noqa: E402
from document_agent import DocumentAgentGraph  # noqa: E402
from document_store import DocumentStore  # noqa: E402

# Same st.secrets -> os.environ bridge as every other page — see
# app_ui.py and CLAUDE.md's "Future deployment".
try:
    for _key in ("GROQ_API_KEY", "ANTHROPIC_API_KEY", "AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_REGION"):
        if _key in st.secrets:
            os.environ.setdefault(_key, st.secrets[_key])
except st.errors.StreamlitSecretNotFoundError:
    pass

st.set_page_config(page_title="Document Agent", page_icon="📄", layout="centered")


@st.cache_resource(show_spinner="Loading Document agent…")
def _load_agent(use_bedrock: bool) -> DocumentAgentGraph:
    # Same interchangeable-provider design as the other agent pages —
    # off = GroqSummarizer, falls back to a templated draft (not a
    # crash) if GROQ_API_KEY is missing or the call fails.
    llm = None if use_bedrock else GroqSummarizer()
    return DocumentAgentGraph(llm=llm)


EXAMPLE_QUERIES = [
    "Submit the Q3 HIPAA access log for review",
    "Approve document review 1",
    "List pending reviews",
]

st.title("📄 Document Agent")
st.caption(
    "A local-simulation FDA/HIPAA record and access-log review tracker "
    "(no real document-management or e-signature system) — ask it to "
    "submit a record for review, sign off on one (approve or reject), "
    "search, or list reviews. Each message is handled independently — "
    "like the other per-agent pages, this page has no memory of earlier "
    "turns in the conversation (see CLAUDE.md's \"Target end product\")."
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
            "the local document store itself makes no AWS/Groq call."
        ),
    )
    st.caption("⚠️ Up to 2 LLM calls (request parsing + synthesis) per request.")
    st.divider()
    st.caption(
        "Known limitation: this is a local JSON-file-backed review "
        "tracker, not a real document-management system — reviews "
        "submitted here only exist within this demo."
    )

    st.divider()
    if st.button("Clear conversation"):
        st.session_state.document_history = []
        st.rerun()

agent = _load_agent(use_bedrock)

if "document_history" not in st.session_state:
    st.session_state.document_history = []

if not st.session_state.document_history:
    st.markdown("**Try an example request:**")
    for q in EXAMPLE_QUERIES:
        if st.button(q, key=f"example::{q}", use_container_width=True):
            st.session_state.pending_document_request = q
            st.rerun()

for turn in st.session_state.document_history:
    with st.chat_message("user"):
        st.write(escape_dollars(turn["request"]))
    with st.chat_message("assistant"):
        st.write(escape_dollars(turn["answer"]))
        with st.expander("Show reasoning trace"):
            st.code("\n".join(turn["trace"]), language=None)

pending = st.session_state.pop("pending_document_request", None)
typed = st.chat_input("What would you like to do? (e.g. submit the Q3 HIPAA access log for review)")
request = pending or typed

if request:
    with st.chat_message("user"):
        st.write(escape_dollars(request))
    with st.chat_message("assistant"):
        with st.spinner("Parsing request, updating the review tracker, synthesizing…"):
            result = agent.handle(request)
        st.write(escape_dollars(result.answer))
        with st.expander("Show reasoning trace"):
            st.code("\n".join(result.trace), language=None)

    st.session_state.document_history.append(
        {"request": request, "answer": result.answer, "trace": result.trace}
    )
    st.rerun()

st.divider()
st.subheader("Pending reviews")
pending_documents = DocumentStore().list_documents("pending")
if pending_documents:
    for n in pending_documents:
        st.write(escape_dollars(f"**#{n['id']} {n['title']}** — {n['doc_type']}, reviewer {n['reviewer']} ({n['created']})"))
else:
    st.caption("No pending reviews in the local store.")
