"""Top-level Verifier agent — reviews a plan produced by
planner_agent.PlannerGraph before OrchestratorGraph dispatches it, as
part of the Orchestrator -> Planner -> Verifier -> domain agents ->
Orchestrator flow described in CLAUDE.md's "Target end product"
section. A *different*, cross-agent Verifier from each domain agent's
own internal verifier_node role (agents.py's/research_agent.py's).

Given the raw query, the planner's proposed subtasks, and the fixed set
of available agent names, it asks an LLM whether the plan is a sensible
decomposition of the request and returns a structured verdict
(`valid`, `feedback`) alongside the usual `answer`/`trace` every agent
in this repo exposes. OrchestratorGraph uses `valid`/`feedback` to
decide whether to dispatch the plan as-is or send it back to the
planner with `feedback` for a retry.

This is NOT a domain agent — it never answers the user's actual
question, and on any LLM failure it fails OPEN (treats the plan as
valid) rather than raising or blocking the pipeline, per CLAUDE.md's
rule that every node calling an external dependency must degrade
gracefully, never leave `.handle()` to raise.
"""
from types import SimpleNamespace
from typing import List, Optional, Sequence, TypedDict, Union

from langgraph.graph import END, StateGraph

from agent_common import default_llm as _default_llm
from agent_common import get_langfuse_handler as _get_langfuse_handler
from agent_common import log_step as _log
from agent_common import traced_invocation as _traced_invocation
from bedrock_llm import BedrockSummarizer, BedrockUnavailable
from groq_llm import GroqSummarizer, GroqUnavailable
from openai_llm import OpenAISummarizer, OpenAIUnavailable
from anthropic_llm import AnthropicSummarizer, AnthropicUnavailable
from planner_agent import _DOC_REVIEWS, _DOC_STATUS, _TXN_AMOUNT, DEFAULT_AGENT, DEFAULT_AVAILABLE_AGENTS, NONE_AGENT, is_reg_concept_query
from verifier_prompts import VERIFIER_SYSTEM_PROMPT, build_verifier_message

Chatter = Union[BedrockSummarizer, GroqSummarizer, OpenAISummarizer, AnthropicSummarizer]
ChatterUnavailable = (BedrockUnavailable, GroqUnavailable, OpenAIUnavailable, AnthropicUnavailable)


class VerifierState(TypedDict, total=False):
    query: str
    history: list
    subtasks: list  # [{"agent": str, "task": str}, ...]
    available_agents: list
    valid: bool
    feedback: str
    answer: str
    trace: List[str]


# --- Node functions ----------------------------------------------------


def _parse_verification(raw: str):
    """Tolerant parse of the verifier LLM's reply — case-insensitive on
    VALID/INVALID, same tolerant-parsing spirit as planner_agent.py's
    _parse_plan. Anything that doesn't clearly say INVALID is treated
    as valid (fail open on an unparseable reply, same reasoning as
    verify_node's LLM-failure handling below)."""
    stripped = raw.strip()
    first_line = stripped.splitlines()[0].strip().lower() if stripped else ""
    if first_line.startswith("invalid"):
        feedback = ""
        for line in stripped.splitlines()[1:]:
            line = line.strip()
            if line.lower().startswith("feedback:"):
                feedback = line.split(":", 1)[1].strip()
                break
        return False, feedback
    return True, ""


def verify_node(state: VerifierState, *, llm: Chatter, available_agents) -> dict:
    query = state["query"]
    subtasks = state["subtasks"]
    if len(subtasks) == 1 and subtasks[0]["agent"] == NONE_AGENT:
        # A deliberate "no agent needed" plan is trivially valid — skip
        # the LLM call entirely rather than asking it to judge a plan
        # that routes nowhere (see GitHub issue #9).
        trace = _log(state, "Verifier", "plan routes to no agent; valid by definition, skipping LLM call")
        return {"valid": True, "feedback": "", "answer": "VALID", "trace": trace}
    if len(subtasks) == 1 and subtasks[0]["agent"] == DEFAULT_AGENT and _TXN_AMOUNT.match(query):
        # A transaction report routed whole to compliance is the plan the
        # planner's issue-#24 guard exists to produce. Measured: the LLM
        # verifier rejects it ~100% (asks for calendar/document "pieces" the
        # user never requested), and the retry then drops the transaction
        # details and adds an unrequested case/document agent.
        trace = _log(state, "Verifier", "transaction report routed to compliance; valid by definition, skipping LLM call")
        return {"valid": True, "feedback": "", "answer": "VALID", "trace": trace}
    if len(subtasks) == 1 and subtasks[0]["agent"] == "document" and (_DOC_STATUS.match(query) or _DOC_REVIEWS.match(query)):
        # Issue #27: a document-tracker status lookup routed whole to the
        # document agent is the plan the planner's issue-#22 guard produces;
        # the LLM verifier sometimes rejected it, and the retry could land on
        # compliance. Deterministic cue, so no LLM call.
        trace = _log(state, "Verifier", "document-review status lookup routed to document; valid by definition, skipping LLM call")
        return {"valid": True, "feedback": "", "answer": "VALID", "trace": trace}
    if len(subtasks) == 1 and subtasks[0]["agent"] == DEFAULT_AGENT and is_reg_concept_query(query):
        # #43: a terse regulatory-concept/comparison question ("ctr vs sar
        # difference") routed whole to compliance is the plan the planner's
        # guard produces; the LLM verifier rejected it 3/3 ("assign to
        # research"). Deterministic cue, so no LLM call.
        trace = _log(state, "Verifier", "regulatory-concept question routed to compliance; valid by definition, skipping LLM call")
        return {"valid": True, "feedback": "", "answer": "VALID", "trace": trace}
    try:
        raw = llm.chat(
            VERIFIER_SYSTEM_PROMPT, build_verifier_message(query, subtasks, available_agents, state.get("history"))
        )
        valid, feedback = _parse_verification(raw)
        trace = _log(state, "Verifier", f"verdict -> {'VALID' if valid else 'INVALID: ' + feedback}")
    except ChatterUnavailable as exc:
        # Fail open: a Verifier outage must never block the whole
        # Orchestrator pipeline, same "never drop real content on an
        # LLM failure" principle this repo applies elsewhere.
        valid, feedback = True, ""
        trace = _log(state, "Verifier", f"LLM unavailable ({exc}); failing open as VALID")

    answer = "VALID" if valid else f"INVALID: {feedback}"
    return {"valid": valid, "feedback": feedback, "answer": answer, "trace": trace}


class VerifierGraph:
    """Builds and runs the single-node Verifier graph (`verify -> END`).
    `available_agents` is the fixed set of domain-agent names the plan
    may legally route to — OrchestratorGraph passes its own
    `agents.keys()` so it stays in sync with the Planner's own roster;
    defaults to planner_agent.DEFAULT_AVAILABLE_AGENTS when run
    standalone, same default as PlannerGraph."""

    def __init__(self, llm: Optional[Chatter] = None, available_agents: Optional[Sequence[str]] = None):
        self.llm = llm or _default_llm()
        self.available_agents = (
            list(available_agents) if available_agents is not None else list(DEFAULT_AVAILABLE_AGENTS)
        )
        self.langfuse_handler = _get_langfuse_handler()
        self.app = self._build_graph()

    def _build_graph(self):
        graph = StateGraph(VerifierState)
        graph.add_node("verify", lambda s: verify_node(s, llm=self.llm, available_agents=self.available_agents))
        graph.set_entry_point("verify")
        graph.add_edge("verify", END)
        return graph.compile()

    def handle(self, query: str, subtasks: list, history: Optional[list] = None) -> SimpleNamespace:
        # Note: unlike every other agent's .handle(), this returns two
        # extra fields (valid, feedback) beyond the usual answer/trace
        # shape — OrchestratorGraph's retry loop needs the structured
        # verdict, not just a rendered string.
        with _traced_invocation(
            self.langfuse_handler, "VerifierGraph", ["verifier"], {"query": query, "subtasks": subtasks}
        ) as (config, set_answer):
            final_state = self.app.invoke(
                {
                    "query": query,
                    "subtasks": subtasks,
                    "history": list(history or []),
                    "available_agents": self.available_agents,
                    "trace": [],
                },
                config=config,
            )
            set_answer(final_state.get("answer"))
        return SimpleNamespace(**final_state)


if __name__ == "__main__":
    from planner_agent import PlannerGraph

    planner = PlannerGraph()
    query = (
        "do we need to file a SAR for a structured cash deposit pattern, "
        "and also look up recent guidance on Kubernetes security"
    )
    plan_result = planner.handle(query)
    verifier = VerifierGraph()
    result = verifier.handle(query, plan_result.subtasks)
    print("\n".join(result.trace))
    print("\n--- VERDICT ---\n")
    print(result.answer)
