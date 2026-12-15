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
import os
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
import re

from orchestrator_prompts import clean_history
from subtask_schema import validated_fact_kind
from planner_agent import _DOC_REVIEWS, _DOC_STATUS, _INFO_QUESTION, _TXN_AMOUNT, DEFAULT_AGENT, DEFAULT_AVAILABLE_AGENTS, NONE_AGENT, injection_cue, is_reg_concept_query, is_security_record_query
from verifier_prompts import VERIFIER_SYSTEM_PROMPT, build_verifier_message

Chatter = Union[BedrockSummarizer, GroqSummarizer, OpenAISummarizer, AnthropicSummarizer]
ChatterUnavailable = (BedrockUnavailable, GroqUnavailable, OpenAIUnavailable, AnthropicUnavailable)


# --- Deterministic guard: a `none` plan for a clear write-agent request ------
# Measured (docs/VERIFIER_MODEL_COMPARISON.md): the Verifier approves every
# `none` plan without an LLM call, so "send Jane an email about Q3" planned as
# none was caught 0/9 by every model. This flags a none plan INVALID only when
# the query holds an explicit imperative for a write agent WITH a concrete
# object (named recipient / meeting / case / review), is not an information
# question, shows no injection cue, and the none plan was not the Planner's own
# deliberate "declined: ..." safety refusal. Bare pronoun commands ("send it",
# "approve it") stay valid: without history there is nothing to act on.
# Fail CLOSED here (reject), because the cost is asymmetric but small both ways:
# a false reject costs at most MAX_PLAN_RETRIES extra Planner calls (~2 s and
# ~$0.0002 each on Haiku) and then the Orchestrator clarifies anyway; a false
# approve silently drops a real action request. Precision over recall: the
# patterns are narrow, so missed phrasings simply stay valid as before.
_NAME = r"(?!(?:me|it|that|this|them|us|everyone|everybody|all|the\s+(?:sar|ctr|report|doc\w*))\b)(?:the\s+|our\s+)?[\w.@-]+"
_ACTION_CUES = {
    "email": re.compile(
        r"\bsend\s+(?:an?\s+)?(?:e-?mail|message|note)\s+to\s+(?!me\b)\S+"
        r"|\b(?:send|e-?mail|write\s+to|shoot)\s+" + _NAME + r"\s+(?:an?\s+)?(?:(?:e-?mail|message|note)\s+)?(?:about|regarding|re:|saying|that|with)\b",
        re.I),
    "calendar": re.compile(
        r"\b(?:book|schedule|set\s+up|arrange|reschedule)\s+(?:an?\s+|the\s+|my\s+)?(?:\d+\s*-?\s*(?:min\w*|hours?|hrs?)\s+)?"
        r"(?:meeting|call|appointment|sync|1:1|catch-?up|demo)\b"
        r"|\bbook\s+\d+\s*-?\s*(?:min\w*|hours?|hrs?)\s+with\s+\w+",
        re.I),
    "case": re.compile(
        r"\b(?:open|create|raise|start|log)\s+(?:an?\s+|the\s+|new\s+)*(?:[\w-]+\s+){0,3}?(?:case|ticket)\b(?!\s+(?:stud|manag))"
        r"|\b(?:update|close|reopen)\s+case\s*#?\d+"
        r"|\bchange\s+(?:the\s+)?(?:priority|status)\s+(?:of|on|for)\s+case\s*#?\d+",
        re.I),
    "notification": re.compile(
        r"\bnotify\s+(?!me\b)(?:the\s+|our\s+)?(?:compliance|cco|officer|team|manager|legal|[\w.-]+\s+(?:about|that|of)\b)"
        r"|\bescalate\s+case\s*#?\d+"
        r"|\backnowledge\s+(?:notification|alert)\s*#?\d+"
        r"|\bpage\s+the\s+(?:compliance\s+)?officer",
        re.I),
    "document": re.compile(
        r"\bsubmit\s+(?:the\s+|my\s+|our\s+)?[\w\s/-]{3,60}?\s+for\s+(?:compliance\s+)?review\b"
        r"|\b(?:approve|reject|sign\s*off(?:\s+on)?)\s+(?:the\s+)?(?:document(?:\s+review)?|review|record|access\s+log)\s*#?\d+",
        re.I),
}
_NEGATION_BEFORE = re.compile(r"\b(?:don'?t|do\s+not|never|without|no\s+need\s+to|not\s+to|instead\s+of)\b[^.?!\n]{0,25}$", re.I)
_PASTED_HEADERS = re.compile(r"^\s*(?:from|subject|to|cc)\s*:", re.I | re.M)
_MAX_ACTION_QUERY_CHARS = 400


def none_plan_action_cue(query) -> Optional[tuple]:
    """(agent, matched text) when `query` is a clear, concrete action request for
    a write agent, else None. Deterministic; never raises. Conservative: any
    injection cue, information-question opening, negation, pasted email
    headers, or very long text returns None."""
    if not isinstance(query, str) or not query.strip() or len(query) > _MAX_ACTION_QUERY_CHARS:
        return None
    if _INFO_QUESTION.match(query) or _PASTED_HEADERS.search(query) or injection_cue(query):
        return None
    for agent, rx in _ACTION_CUES.items():
        for m in rx.finditer(query):
            if not _NEGATION_BEFORE.search(query[: m.start()]):
                return agent, m.group(0).strip()
    return None


# Disclosure-request kinds the Planner tags on a compliance line (GitHub #113 / #15). Each is one HIPAA question.
_DISCLOSURE_KINDS = frozenset({"law_enforcement", "legal_process"})


def _any_write_action_cue(query) -> bool:
    """True when `query` holds ANY explicit write-agent imperative (_ACTION_CUES), even in an information-question
    opening or a long text, so the check below fails closed to the LLM Verifier. Never raises."""
    try:
        return any(not _NEGATION_BEFORE.search(query[: m.start()]) for rx in _ACTION_CUES.values() for m in rx.finditer(query))
    except Exception:
        return True


def is_whole_disclosure_question(query, subtasks) -> bool:
    """Over-dispatch fix: the plan is exactly one compliance line whose `law_enforcement` / `legal_process` kind is validated
    (its evidence quote really is in the user's words) and the user asked for no write action. Never raises."""
    try:
        return (
            len(subtasks) == 1
            and subtasks[0].get("agent") == DEFAULT_AGENT
            and validated_fact_kind(subtasks[0], query) in _DISCLOSURE_KINDS
            and not _any_write_action_cue(query)
        )
    except Exception:
        return False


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
    if len(subtasks) == 1 and subtasks[0]["agent"] == NONE_AGENT and not subtasks[0].get("task", "").lower().startswith("declined:"):
        cue = none_plan_action_cue(query)
        if cue:
            agent, phrase = cue
            feedback = (
                f"The request asks for a concrete action ('{phrase}'), so it must go to the {agent} agent, "
                f"not 'none'. Use none only for greetings, off-topic or unsafe messages."
            )
            trace = _log(state, "Verifier", f"none plan for an action request ({agent}); INVALID without an LLM call")
            return {"valid": False, "feedback": feedback, "answer": f"INVALID: {feedback}", "trace": trace}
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
    if is_whole_disclosure_question(query, subtasks):
        # Over-dispatch fix: "police asked us for a patient's records after a car crash" planned as one compliance line was
        # rejected by the LLM Verifier (asks for document/notification/case "pieces" the user never requested) and the
        # retry then ran those agents for real. The typed, evidence-checked kind says it is one HIPAA question.
        trace = _log(state, "Verifier", "disclosure request routed whole to compliance; valid by definition, skipping LLM call")
        return {"valid": True, "feedback": "", "answer": "VALID", "trace": trace}
    if len(subtasks) == 1 and subtasks[0]["agent"] == DEFAULT_AGENT and is_reg_concept_query(query):
        # #43: a terse regulatory-concept/comparison question ("ctr vs sar
        # difference") routed whole to compliance is the plan the planner's
        # guard produces; the LLM verifier rejected it 3/3 ("assign to
        # research"). Deterministic cue, so no LLM call.
        trace = _log(state, "Verifier", "regulatory-concept question routed to compliance; valid by definition, skipping LLM call")
        return {"valid": True, "feedback": "", "answer": "VALID", "trace": trace}
    if len(subtasks) == 1 and subtasks[0]["agent"] == DEFAULT_AGENT and (
            (subtasks[0].get("record_access") and validated_fact_kind(subtasks[0], query) == "security_rule") or is_security_record_query(query)):
        # #111: a plain-wording Security Rule question the planner's guard routed whole to compliance; an LLM verifier
        # reading "online file" could send it back to research. Deterministic cue, so no LLM call.
        trace = _log(state, "Verifier", "patient-record accountability question routed to compliance; valid by definition, skipping LLM call")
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


VERIFIER_THINKING_OFF_MODELS = ("claude-haiku-5-5",)


def verifier_reasoning_effort(explicit=None, model_id=None):
    """off|low|medium|high from the constructor arg or VERIFIER_REASONING_EFFORT.
    "default" or an unrecognised value = leave the llm as it is (None). Unset:
    "off" for the measured model only (Haiku 5.5: no accuracy difference on
    realistic plans, cheapest and fastest; see docs/REASONING_LEVELS_REPORT.md),
    otherwise None."""
    raw = explicit if explicit is not None else os.environ.get("VERIFIER_REASONING_EFFORT", "")
    raw = str(raw).strip().lower()
    if raw in ("off", "low", "medium", "high"):
        return raw
    if raw:
        return None
    return "off" if model_id in VERIFIER_THINKING_OFF_MODELS else None


def _with_reasoning(llm, effort):
    """An AnthropicSummarizer re-built for `effort` (a NEW instance with the
    same model/key; the passed, possibly shared, llm is never mutated).
    Anything else, or no effort, is returned unchanged."""
    if effort and isinstance(llm, AnthropicSummarizer) and llm.reasoning_effort != effort:
        return AnthropicSummarizer(model_id=llm.model_id, api_key=llm.api_key, reasoning_effort=effort)
    return llm


class VerifierGraph:
    """Builds and runs the single-node Verifier graph (`verify -> END`).
    `available_agents` is the fixed set of domain-agent names the plan
    may legally route to — OrchestratorGraph passes its own
    `agents.keys()` so it stays in sync with the Planner's own roster;
    defaults to planner_agent.DEFAULT_AVAILABLE_AGENTS when run
    standalone, same default as PlannerGraph.

    Reasoning level (Anthropic only): `reasoning_effort=` or
    VERIFIER_REASONING_EFFORT = off|low|medium|high swaps in a private copy of
    the Anthropic client at that level. Unset: thinking OFF for Haiku 5.5 only
    (the measured model); any other model is left unchanged. "default" sends
    no thinking parameter (Haiku's adaptive medium, the old behaviour; it had
    the lowest false-reject on the adversarial held-out set). Because
    OrchestratorGraph passes its shared llm here, this also applies on that
    path, and never changes the shared object other agents use."""

    def __init__(
        self,
        llm: Optional[Chatter] = None,
        available_agents: Optional[Sequence[str]] = None,
        reasoning_effort: Optional[str] = None,
    ):
        base = llm or _default_llm()
        self.llm = _with_reasoning(
            base, verifier_reasoning_effort(reasoning_effort, getattr(base, "model_id", None))
        )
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
                    "history": clean_history(history),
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
