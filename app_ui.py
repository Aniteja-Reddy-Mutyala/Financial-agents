#!/usr/bin/env python3
"""Streamlit chat UI — main entry point. Backed by the top-level
Orchestrator (src/orchestrator_agent.py), not the Compliance agent
directly, so one chat box can route a question to the Compliance
agent, the Research agent, or both, and get back one composed answer
(see CLAUDE.md's "Target end product" / "Cross-agent integration").

The Research, Orchestrator, and Planner agents each also keep their
own dedicated page under pages/ for exercising one agent in isolation
— this file doesn't replace those, it's the Orchestrator-driven
default experience on top of them.

Presentation layer only — all business logic stays in
src/orchestrator_agent.py (which calls into src/agents.py/
src/research_agent.py unchanged). Run with:

    streamlit run app_ui.py

See the `edit-compliance-ui` skill before changing this file.
"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import streamlit as st  # noqa: E402

import ui_providers  # noqa: E402
from ui_text import escape_dollars  # noqa: E402
from orchestrator_agent import OrchestratorGraph  # noqa: E402
from planner_agent import AGENT_DISPLAY_NAMES, DEFAULT_AVAILABLE_AGENTS  # noqa: E402

# Streamlit Community Cloud injects secrets via st.secrets, not os.environ
# (and has no ~/.aws/credentials) — bridge them so every module here that
# reads via os.environ keeps working unchanged. Locally, with no
# secrets.toml, st.secrets raises StreamlitSecretNotFoundError on access
# (not just an empty mapping), so this is wrapped to stay a no-op there.
try:
    for _key in ("GROQ_API_KEY", "ANTHROPIC_API_KEY", "AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_REGION"):
        if _key in st.secrets:
            os.environ.setdefault(_key, st.secrets[_key])
except st.errors.StreamlitSecretNotFoundError:
    pass

st.set_page_config(page_title="Multi-Agent Assistant", page_icon="🧭", layout="centered")


@st.cache_resource(show_spinner="Loading agents…")
def _load_agent(mode: str) -> OrchestratorGraph:
    # One provider mode per cached agent (groq | bedrock | anthropic). The
    # Orchestrator passes its llm down to the domain agents, so the mode
    # controls planning, composing and every domain agent's answers; the
    # anthropic mode reuses the Orchestrator's own LLM_PROVIDER=anthropic
    # mapping (see src/ui_providers.py).
    return ui_providers.build_orchestrator(mode)


def _answer_body(answer: str) -> str:
    """Drop a trailing "Citations: ..." line if present — the Compliance
    agent's own answer format (demo.py wants it inline; this UI would
    otherwise render it twice when a single-compliance-subtask plan
    forwards that answer verbatim). A composed multi-agent answer
    generally won't have this trailing line at all, so this is a no-op
    for those."""
    return answer.rsplit("\n\nCitations:", 1)[0]


def _routed_badge(subtasks) -> str:
    agents_used = sorted({s["agent"] for s in subtasks}) if subtasks else []
    return "Routed to: " + ", ".join(agents_used) if agents_used else ""


EXAMPLE_QUERIES = [
    "Do we need to file a SAR for a structured cash deposit pattern?",
    "What is the CTR threshold for a cash deposit?",
    "What safeguards does HIPAA require for protected health information?",
    "Look up recent guidance on Kubernetes security best practices",
    "Do we need to file a SAR for a structured cash deposit, and also look up recent Kubernetes security guidance",
    "Book a 30 minute meeting with the compliance officer next Tuesday at 2pm",
]

st.title("🧭 Multi-Agent Assistant")
# Built from the roster so a newly added agent can't silently go missing here.
_ROSTER_DESCRIPTIONS = {
    "compliance": "BSA/AML, FDA e-records, HIPAA, SOX — grounded via Amazon Bedrock",
    "research": "open web search",
    "calendar": "local-simulation calendar",
    "email": "local-simulation mailbox",
    "case": "local-simulation case tracker",
    "notification": "local-simulation notification log",
    "document": "local-simulation document-review tracker",
}
_roster = ", ".join(
    f"the {AGENT_DISPLAY_NAMES[a]} agent ({_ROSTER_DESCRIPTIONS[a]})"
    if a in _ROSTER_DESCRIPTIONS
    else f"the {AGENT_DISPLAY_NAMES.get(a, a.capitalize())} agent"
    for a in DEFAULT_AVAILABLE_AGENTS
)
st.caption(
    "Ask anything — this routes through the top-level Orchestrator, which "
    f"plans whether your question needs {_roster}, or a combination, "
    "runs whichever agent(s) it picks, and composes one final answer."
)

with st.sidebar:
    st.header("Settings")
    mode = st.radio(
        "LLM provider for planning/composing/answers",
        options=list(ui_providers.MODE_LABELS),
        format_func=ui_providers.MODE_LABELS.get,
        index=0,
        help=(
            "Groq = open-weight model (needs GROQ_API_KEY; nothing auto-loads "
            ".env, source it before `streamlit run`). Bedrock = Amazon Nova "
            "Micro. Anthropic = Haiku via the billed Anthropic API (needs "
            "ANTHROPIC_API_KEY), with calendar/case/notification on Nova Micro. "
            "If a key is missing or a call fails, each step falls back to its "
            "own templated answer rather than crashing. The Compliance "
            "agent's retrieval is always a real, billed Bedrock embedding "
            "call regardless of this choice."
        ),
    )
    if mode == ui_providers.MODE_ANTHROPIC and not ui_providers.anthropic_available():
        st.warning(
            "ANTHROPIC_API_KEY is not set (or the `anthropic` package is "
            "missing) — using Groq instead."
        )
        mode = ui_providers.MODE_GROQ
    if mode == ui_providers.MODE_ANTHROPIC:
        st.caption(ui_providers.anthropic_mapping_caption())
        st.caption(
            "⚠️ Up to ~7 extra billed LLM calls (plan + verify, retried up to "
            "twice each, + compose) on top of whichever agent(s) the plan "
            "dispatches to."
        )
    elif mode == ui_providers.MODE_BEDROCK:
        st.caption(
            "⚠️ Up to ~7 extra real, billed AWS calls (plan + verify, "
            "retried up to twice each, + compose) on top of whichever "
            "agent(s) the plan dispatches to — the Compliance agent's "
            "own call and real embedding retrieval, and/or the Research "
            "agent's calls and web search, and/or the local-simulation "
            "Calendar/Email/Case/Notification/Document agents' calls against "
            "their local stores."
        )
    else:
        st.caption(
            "⚠️ Up to ~7 extra Groq calls (plan + verify, retried up to "
            "twice each, + compose) on top of whichever agent(s) the "
            "plan dispatches to — the Compliance agent's own Groq call "
            "and real, billed embedding retrieval (no free retrieval "
            "mode), and/or the Research agent's Groq calls and free web "
            "search, and/or the local-simulation Calendar/Email/Case/"
            "Notification/Document agents' Groq calls against their local stores."
        )

    st.divider()
    st.caption(
        "Known limitations: the Verifier only checks the plan's agent "
        "routing, not the domain agents' final answers — four U.S.-only "
        "compliance domains (no GDPR/SOC2); unverified LLM citations "
        "(see README's \"Honest limitations\")."
    )

    st.divider()
    if st.button("Clear conversation"):
        st.session_state.history = []
        st.rerun()

agent = _load_agent(mode)

if "history" not in st.session_state:
    st.session_state.history = []

if not st.session_state.history:
    st.markdown("**Try an example question:**")
    for q in EXAMPLE_QUERIES:
        if st.button(q, key=f"example::{q}", use_container_width=True):
            st.session_state.pending_query = q
            st.rerun()

for turn in st.session_state.history:
    with st.chat_message("user"):
        st.write(escape_dollars(turn["query"]))
    with st.chat_message("assistant"):
        badge = _routed_badge(turn["subtasks"])
        if badge:
            st.caption(badge)
        st.write(escape_dollars(_answer_body(turn["answer"])))
        with st.expander("Show reasoning trace"):
            st.code("\n".join(turn["trace"]), language=None)

pending = st.session_state.pop("pending_query", None)
typed = st.chat_input("Ask a compliance or research question…")
query = pending or typed

if query:
    with st.chat_message("user"):
        st.write(escape_dollars(query))
    with st.chat_message("assistant"):
        with st.spinner("Planning, dispatching to agent(s), composing…"):
            result = agent.handle(query, history=st.session_state.history)
        badge = _routed_badge(result.subtasks)
        if badge:
            st.caption(badge)
        st.write(escape_dollars(_answer_body(result.answer)))
        with st.expander("Show reasoning trace"):
            st.code("\n".join(result.trace), language=None)

    st.session_state.history.append(
        {
            "query": query,
            "answer": result.answer,
            "subtasks": result.subtasks,
            "trace": result.trace,
        }
    )
    st.rerun()
