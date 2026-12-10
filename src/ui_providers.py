"""Provider modes for app_ui.py's single sidebar selector — no Streamlit
imports, so it is testable offline.

"anthropic" builds the Orchestrator exactly as LLM_PROVIDER=anthropic does
(no explicit llm=: every agent shares the Haiku llm, and
default_planner_llm keeps the Planner on Haiku). SUBAGENT_PROVIDER, if set
in the environment, still moves calendar/case/notification (see
orchestrator_agent.default_subagent_llm); the caption mentions it.
"""
import importlib.util
import os

from anthropic_llm import DEFAULT_MODEL_ID as ANTHROPIC_MODEL
from bedrock_llm import DEFAULT_MODEL_ID as BEDROCK_MODEL
from orchestrator_agent import OrchestratorGraph

MODE_GROQ = "groq"
MODE_BEDROCK = "bedrock"
MODE_ANTHROPIC = "anthropic"

MODE_LABELS = {
    MODE_GROQ: "Groq (open-weight, default)",
    MODE_BEDROCK: "Amazon Bedrock (Nova Micro)",
    MODE_ANTHROPIC: "Anthropic Haiku (all agents)",
}


def anthropic_available() -> bool:
    """True when ANTHROPIC_API_KEY is set and the `anthropic` package imports."""
    return bool(os.environ.get("ANTHROPIC_API_KEY")) and importlib.util.find_spec("anthropic") is not None


def anthropic_mapping_caption() -> str:
    return (
        f"{ANTHROPIC_MODEL} (billed Anthropic API): planner, verifier, composer "
        "and every agent (compliance, research, calendar, email, case, "
        "notification, document). Compliance retrieval is always billed "
        "Bedrock embeddings. Setting SUBAGENT_PROVIDER=bedrock in the server "
        f"environment moves calendar/case/notification to {BEDROCK_MODEL}."
    )


_COST_TAIL = (
    " (plan + verify, retried up to twice each, + compose) on top of "
    "whichever agent(s) the plan dispatches to"
)


def cost_caption(mode: str) -> str:
    """Sidebar cost warning, worded for the provider actually in use. Unknown
    modes behave as Groq, matching build_orchestrator."""
    if mode == MODE_ANTHROPIC:
        return (
            "⚠️ Up to ~7 extra billed Anthropic calls" + _COST_TAIL
            + " — every agent's calls (Compliance, Research, Calendar, Email, "
            "Case, Notification, Document) are billed Anthropic calls too; "
            "Compliance retrieval is real, billed Bedrock embeddings."
        )
    if mode == MODE_BEDROCK:
        return (
            "⚠️ Up to ~7 extra real, billed AWS calls" + _COST_TAIL
            + " — the Compliance agent's own call and real embedding "
            "retrieval, and/or the Research agent's calls and web search, "
            "and/or the local-simulation Calendar/Email/Case/Notification/"
            "Document agents' calls against their local stores."
        )
    return (
        "⚠️ Up to ~7 extra Groq calls" + _COST_TAIL
        + " — the Compliance agent's own Groq call and real, billed "
        "embedding retrieval (no free retrieval mode), and/or the Research "
        "agent's Groq calls and free web search, and/or the local-simulation "
        "Calendar/Email/Case/Notification/Document agents' Groq calls "
        "against their local stores."
    )


def build_orchestrator(mode: str) -> OrchestratorGraph:
    """Build the Orchestrator for a mode. Unknown modes behave as Groq."""
    if mode == MODE_BEDROCK:
        return OrchestratorGraph(llm=None)
    if mode == MODE_ANTHROPIC:
        # Same construction path as LLM_PROVIDER=anthropic; the env var is
        # set only while the graph is built, then restored.
        prev = os.environ.get("LLM_PROVIDER")
        os.environ["LLM_PROVIDER"] = "anthropic"
        try:
            return OrchestratorGraph()
        finally:
            if prev is None:
                os.environ.pop("LLM_PROVIDER", None)
            else:
                os.environ["LLM_PROVIDER"] = prev
    from groq_llm import GroqSummarizer

    return OrchestratorGraph(llm=GroqSummarizer())
