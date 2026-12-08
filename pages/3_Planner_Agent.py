#!/usr/bin/env python3
"""Streamlit page for the top-level Planner (planner_agent.py) — splits
a query into agent_name: subtask lines, standalone (no dispatch/compose
— that's OrchestratorGraph's job, see pages/2_Orchestrator_Agent.py).
Auto-discovered by Streamlit's multipage convention, same as
pages/1_Research_Agent.py / pages/2_Orchestrator_Agent.py.

Presentation layer only — all business logic stays in
src/planner_agent.py.
"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import streamlit as st  # noqa: E402

from groq_llm import GroqSummarizer  # noqa: E402
from ui_text import escape_dollars  # noqa: E402
from planner_agent import PlannerGraph, roster_phrase  # noqa: E402

# Same st.secrets -> os.environ bridge as app_ui.py / the other pages —
# each Streamlit page script runs independently, so this needs to be
# here too. See CLAUDE.md's "Future deployment".
try:
    for _key in ("GROQ_API_KEY", "ANTHROPIC_API_KEY", "AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_REGION"):
        if _key in st.secrets:
            os.environ.setdefault(_key, st.secrets[_key])
except st.errors.StreamlitSecretNotFoundError:
    pass

st.set_page_config(page_title="Planner Agent", page_icon="🗺️", layout="centered")


@st.cache_resource(show_spinner="Loading Planner agent…")
def _load_agent(use_bedrock: bool) -> PlannerGraph:
    # Same interchangeable-provider design as the other pages — off =
    # GroqSummarizer. available_agents defaults to
    # planner_agent.DEFAULT_AVAILABLE_AGENTS, the same roster
    # OrchestratorGraph's own defaults use.
    llm = None if use_bedrock else GroqSummarizer()
    return PlannerGraph(llm=llm)


st.title("🗺️ Planner Agent")
st.caption(
    f"Give it a request that may span the {roster_phrase()} agents — it "
    "splits the request into one subtask per agent that's actually needed. "
    "It does not dispatch to those "
    "agents or compose a final answer itself (see the Orchestrator "
    "Agent page for the full plan -> dispatch -> compose flow)."
)

with st.sidebar:
    st.header("Settings")
    use_bedrock = st.toggle(
        "Use live Bedrock for planning",
        value=False,
        help=(
            "On = Amazon Nova Micro splits the request into subtasks. "
            "Off = Groq's open-weight model instead (needs "
            "GROQ_API_KEY). This page only plans — it never calls the "
            "domain agents, so no retrieval/web-search "
            "cost either way."
        ),
    )
    st.divider()
    st.caption(
        "Known limitation: the plan's agent choice isn't verified "
        "against the query — a wrong plan would dispatch to the wrong "
        "agent(s) downstream, the same structural risk as the "
        "Compliance agent's own intent classifier (see README's "
        "\"Honest limitations\")."
    )

agent = _load_agent(use_bedrock)

query = st.text_area("Request")

if st.button("Plan", type="primary"):
    if not query.strip():
        st.warning("Enter a request.")
    else:
        with st.spinner("Planning…"):
            result = agent.handle(query)

        st.write(escape_dollars(result.answer))
        with st.expander("Show reasoning trace"):
            st.code("\n".join(result.trace), language=None)
