"""Top-level Orchestrator -> Planner -> domain agents -> Orchestrator
flow, as scoped in CLAUDE.md's "Target end product" / "Cross-agent
integration" section — a *different*, cross-agent pair from each domain
agent's own internal Orchestrator/Planner node roles (agents.py's
classify_intent_node/planner_node, research_agent.py's equivalents).

This is the one call site meant to receive a raw user query, decide
which existing domain agent(s) (ComplianceAgentGraph, ResearchAgentGraph,
...) it needs, run each one via its existing, unchanged `.handle(...)`
entry point, and compose their answers into one final response.

Graph shape:

    plan -> verify -> dispatch -> compose -> END
              ^           |
              |__ (retry, with feedback, if the Verifier rejects the
                   plan and MAX_PLAN_RETRIES hasn't been reached yet)

`plan` delegates to `planner_agent.PlannerGraph` — its own standalone
agent module — to split the query into subtasks, one per agent that's
actually needed. `verify` delegates to `verifier_agent.VerifierGraph`
to judge whether that plan is a sensible decomposition; if it isn't and
retries remain, the graph loops back to `plan` with the verifier's
feedback so the planner can correct itself, up to `MAX_PLAN_RETRIES`
times, after which it proceeds anyway (fail open — a plan rejected
every time is still better than never answering). `dispatch` calls each
assigned agent's `.handle(...)` in turn — no per-agent special-casing,
just a lookup in self.agents keyed by the planner's own agent names.
`compose` returns a single agent's answer untouched (no extra LLM call
needed) or, when more than one agent ran, asks the LLM to weave them
into one coherent answer.
"""
from types import SimpleNamespace
from typing import Dict, List, Optional, TypedDict, Union

from langgraph.graph import END, StateGraph

from agent_common import default_llm as _default_llm
from agent_common import get_langfuse_handler as _get_langfuse_handler
from agent_common import log_step as _log
from agent_common import traced_invocation as _traced_invocation
from agents import ComplianceAgentGraph
from bedrock_llm import BedrockSummarizer, BedrockUnavailable
from calendar_agent import CalendarAgentGraph
from case_agent import CaseAgentGraph
from email_agent import EmailAgentGraph
from groq_llm import GroqSummarizer, GroqUnavailable
from notification_agent import NotificationAgentGraph
from orchestrator_prompts import COMPOSER_SYSTEM_PROMPT, build_composer_message
from planner_agent import PlannerGraph
from research_agent import ResearchAgentGraph
from verifier_agent import VerifierGraph

Chatter = Union[BedrockSummarizer, GroqSummarizer]
ChatterUnavailable = (BedrockUnavailable, GroqUnavailable)

# How many times a rejected plan gets sent back to the planner with the
# verifier's feedback before the orchestrator gives up and dispatches
# the last plan anyway (fail open — see route_after_verify below).
MAX_PLAN_RETRIES = 2


class OrchestratorState(TypedDict, total=False):
    query: str
    subtasks: list  # [{"agent": str, "task": str}, ...]
    subtask_results: list  # same, plus {"answer": str, "trace": list}
    retry_count: int
    verifier_feedback: str
    valid: bool
    answer: str
    trace: List[str]


# --- Node functions ---------------------------------------------------------


def planner_dispatch_node(state: OrchestratorState, *, planner: PlannerGraph) -> dict:
    result = planner.handle(state["query"], feedback=state.get("verifier_feedback", ""))
    trace = list(state.get("trace", []))
    trace.extend(result.trace)
    return {"subtasks": result.subtasks, "trace": trace}


def verify_dispatch_node(state: OrchestratorState, *, verifier: VerifierGraph) -> dict:
    result = verifier.handle(state["query"], state["subtasks"])
    trace = list(state.get("trace", []))
    trace.extend(result.trace)
    return {"valid": result.valid, "verifier_feedback": result.feedback, "trace": trace}


def route_after_verify(state: OrchestratorState) -> str:
    if state.get("valid", True):
        return "dispatch"
    retry_count = state.get("retry_count", 0)
    if retry_count < MAX_PLAN_RETRIES:
        return "retry"
    return "give_up"


def increment_retry_node(state: OrchestratorState) -> dict:
    retry_count = state.get("retry_count", 0) + 1
    trace = _log(state, "Orchestrator", f"plan rejected ({state.get('verifier_feedback', '')}); retry {retry_count}/{MAX_PLAN_RETRIES}")
    return {"retry_count": retry_count, "trace": trace}


def give_up_node(state: OrchestratorState) -> dict:
    trace = _log(
        state,
        "Orchestrator",
        f"proceeding with unverified plan after {state.get('retry_count', 0)} retries",
    )
    return {"trace": trace}


def dispatch_node(state: OrchestratorState, *, agents: Dict[str, object]) -> dict:
    results = []
    trace = list(state.get("trace", []))
    for subtask in state["subtasks"]:
        agent = agents[subtask["agent"]]
        result = agent.handle(subtask["task"])
        results.append({**subtask, "answer": result.answer, "trace": list(result.trace)})
        trace.append(f"[Planner] dispatched to {subtask['agent']}: '{subtask['task']}'")
        trace.extend(f"  [{subtask['agent']}] {line}" for line in result.trace)
    return {"subtask_results": results, "trace": trace}


def compose_node(state: OrchestratorState, *, llm: Chatter) -> dict:
    results = state["subtask_results"]
    if len(results) == 1:
        # Nothing to compose — forward the one agent's answer verbatim,
        # with no extra LLM call needed (and nothing for one to add).
        trace = _log(state, "Orchestrator", f"single agent ({results[0]['agent']}) — forwarding its answer")
        return {"answer": results[0]["answer"], "trace": trace}

    try:
        answer = llm.chat(COMPOSER_SYSTEM_PROMPT, build_composer_message(state["query"], results))
        trace = _log(state, "Orchestrator", f"composed via {llm.model_id}")
    except ChatterUnavailable as exc:
        # Non-LLM fallback: show each agent's own answer rather than
        # losing the content, same principle as the domain agents'
        # template-draft fallbacks.
        parts = [f"[{r['agent']}] {r['answer']}" for r in results]
        answer = "\n\n".join(parts)
        trace = _log(state, "Orchestrator", f"LLM unavailable ({exc}); concatenating agent answers")
    return {"answer": answer, "trace": trace}


class OrchestratorGraph:
    """Builds and runs the top-level Orchestrator -> Planner -> domain
    agents -> Orchestrator graph. `agents` defaults to one each of
    ComplianceAgentGraph, ResearchAgentGraph, CalendarAgentGraph,
    EmailAgentGraph, CaseAgentGraph, and NotificationAgentGraph, keyed by the same names the planner is told about
    — override for tests, or to add a future agent without touching
    this class. `planner` defaults to a PlannerGraph built with this
    orchestrator's own `llm` and `agents.keys()` — override only for
    tests that need to inspect/stub planning behavior directly.
    `verifier` defaults the same way to a VerifierGraph checking each
    plan before dispatch; see MAX_PLAN_RETRIES above for the retry cap."""

    def __init__(
        self,
        llm: Optional[Chatter] = None,
        agents: Optional[Dict[str, object]] = None,
        planner: Optional[PlannerGraph] = None,
        verifier: Optional[VerifierGraph] = None,
    ):
        self.llm = llm or _default_llm()
        # Pass self.llm down to the default agents too — otherwise each
        # one would call its own _default_llm() internally and always
        # pick Bedrock unless LLM_PROVIDER=groq is set in the process
        # env, silently ignoring whatever provider this orchestrator was
        # actually built with (e.g. a UI toggle). Only applies to these
        # defaults — an explicit `agents=` override (tests, a future
        # agent) is used exactly as given.
        self.agents = agents if agents is not None else {
            "compliance": ComplianceAgentGraph(llm=self.llm),
            "research": ResearchAgentGraph(llm=self.llm),
            "calendar": CalendarAgentGraph(llm=self.llm),
            "email": EmailAgentGraph(llm=self.llm),
            "case": CaseAgentGraph(llm=self.llm),
            "notification": NotificationAgentGraph(llm=self.llm),
        }
        # Same reasoning applies to the planner: build it with this
        # orchestrator's own llm (not PlannerGraph's own _default_llm())
        # and this orchestrator's own agent keys, so the two stay in
        # sync without this class special-casing agent names.
        self.planner = planner or PlannerGraph(llm=self.llm, available_agents=list(self.agents.keys()))
        # Same reasoning as the planner above: pass this orchestrator's
        # own llm and agent keys down explicitly rather than letting
        # VerifierGraph resolve its own defaults.
        self.verifier = verifier or VerifierGraph(llm=self.llm, available_agents=list(self.agents.keys()))
        self.langfuse_handler = _get_langfuse_handler()
        self.app = self._build_graph()

    def _build_graph(self):
        graph = StateGraph(OrchestratorState)
        graph.add_node("plan", lambda s: planner_dispatch_node(s, planner=self.planner))
        graph.add_node("verify", lambda s: verify_dispatch_node(s, verifier=self.verifier))
        graph.add_node("retry", increment_retry_node)
        graph.add_node("give_up", give_up_node)
        graph.add_node("dispatch", lambda s: dispatch_node(s, agents=self.agents))
        graph.add_node("compose", lambda s: compose_node(s, llm=self.llm))

        graph.set_entry_point("plan")
        graph.add_edge("plan", "verify")
        graph.add_conditional_edges(
            "verify",
            route_after_verify,
            {"dispatch": "dispatch", "retry": "retry", "give_up": "give_up"},
        )
        graph.add_edge("retry", "plan")
        graph.add_edge("give_up", "dispatch")
        graph.add_edge("dispatch", "compose")
        graph.add_edge("compose", END)
        return graph.compile()

    def handle(self, query: str) -> SimpleNamespace:
        with _traced_invocation(
            self.langfuse_handler, "OrchestratorGraph", ["orchestrator"], {"query": query}
        ) as (config, set_answer):
            final_state = self.app.invoke({"query": query, "trace": []}, config=config)
            set_answer(final_state.get("answer"))
        return SimpleNamespace(**final_state)


if __name__ == "__main__":
    orch = OrchestratorGraph()
    result = orch.handle(
        "do we need to file a SAR for a structured cash deposit pattern, "
        "and also look up recent guidance on Kubernetes security"
    )
    print("\n".join(result.trace))
    print("\n--- ANSWER ---\n")
    print(result.answer)
