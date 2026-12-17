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
              ^   |       |
              |   |_______|__ (clarify -> END, when the plan routes to
              |                no agent at all — see "none" below)
              |__ (retry, with feedback, if the Verifier rejects the
                   plan and MAX_PLAN_RETRIES hasn't been reached yet)

`plan` delegates to `planner_agent.PlannerGraph` — its own standalone
agent module — to split the query into subtasks, one per agent that's
actually needed, or a single "none" pseudo-subtask when the request
isn't a genuine request for any agent (a greeting, gibberish, an
off-topic question). `verify` delegates to `verifier_agent.VerifierGraph`
to judge whether that plan is a sensible decomposition (a "none" plan
is valid by definition, no LLM call needed); if it isn't and retries
remain, the graph loops back to `plan` with the verifier's feedback so
the planner can correct itself, up to `MAX_PLAN_RETRIES` times. A valid
"none" plan short-circuits to `clarify`, a static answer with no
domain-agent dispatch and no retrieval/LLM call. After retries are
exhausted on an invalid plan, the graph gives up and dispatches anyway
(fail open — a plan rejected every time is still better than never
answering) — UNLESS that final plan is only a generic DEFAULT_AGENT
fallback (the Planner never managed a real plan at all), in which case
it answers with the same clarification instead of spending a billed
call on a hopeless guess (see GitHub issue #9). `dispatch` calls each
assigned agent's `.handle(...)` in turn — no per-agent special-casing,
just a lookup in self.agents keyed by the planner's own agent names.
`compose` returns a single agent's answer untouched (no extra LLM call
needed) or, when more than one agent ran, asks the LLM to weave them
into one coherent answer.
"""
import inspect
import re
import os
from types import SimpleNamespace
from typing import Dict, List, Optional, TypedDict, Union

from langgraph.graph import END, StateGraph

from agent_common import STATUS_FAILED, STATUS_OK, cut_at_boundary
from agent_common import default_llm as _default_llm
from agent_common import get_langfuse_handler as _get_langfuse_handler
from agent_common import log_step as _log
from agent_common import strip_prose_placeholders as _strip_prose_placeholders
from agent_common import traced_invocation as _traced_invocation
from agents import ANSWER_THINKING_OFF_MODELS, ComplianceAgentGraph
from bedrock_llm import BedrockSummarizer, BedrockUnavailable
from calendar_agent import CalendarAgentGraph
from case_agent import CaseAgentGraph
from claim_guards import case_notification_gap_note, strip_unbacked_completion_claims, strip_unsupported_promises
from email_agent import EmailAgentGraph
from groq_llm import GroqSummarizer, GroqUnavailable
from openai_llm import OpenAISummarizer, OpenAIUnavailable
from anthropic_llm import AnthropicSummarizer, AnthropicUnavailable
from document_agent import DocumentAgentGraph
from help_agent import HelpAgent
from notification_agent import NotificationAgentGraph
from orchestrator_prompts import COMPOSER_SYSTEM_PROMPT, MAX_HISTORY_TURNS, build_composer_message, clean_history
import scope_parts
from record_query import is_list_or_account_task
from planner_agent import NONE_AGENT, PLANNER_FALLBACK_NOTE, PlannerGraph, case_ids_in_history, default_planner_llm, roster_phrase
from research_agent import ResearchAgentGraph
from threshold_facts import THRESHOLD_ASK, extract_amounts
from subtask_schema import order_by_same_turn, resolve_subtask_task, validated_bsa_topic, validated_fact_kind, validated_needs_context
from subtask_schema import structured_plan_enabled as _structured_plan_enabled
from verifier_agent import VerifierGraph

Chatter = Union[BedrockSummarizer, GroqSummarizer, OpenAISummarizer, AnthropicSummarizer]
ChatterUnavailable = (BedrockUnavailable, GroqUnavailable, OpenAIUnavailable, AnthropicUnavailable)

# How many times a rejected plan gets sent back to the planner with the
# verifier's feedback before the orchestrator gives up and dispatches
# the last plan anyway (fail open — see route_after_verify below).
MAX_PLAN_RETRIES = 2


class OrchestratorState(TypedDict, total=False):
    query: str
    history: list  # recent [{"query": str, "answer": str}, ...] turns, oldest first
    subtasks: list  # [{"agent": str, "task": str}, ...]
    declined: list  # [{"quote": str}, ...] validated off-topic parts of a mixed message (issue #35)
    subtask_results: list  # same, plus {"answer": str, "trace": list}
    used_fallback: bool
    planner_failed: bool  # planner LLM call failed; routing was a keyword fallback (issue #57)
    retry_count: int
    verifier_feedback: str
    valid: bool
    answer: str
    trace: List[str]


# --- Node functions ---------------------------------------------------------


# Issue #31 follow-up: a message that is only an acknowledgement gets a static
# reply in code - no planner/verifier LLM call, no dispatch. Every token must be
# an acknowledgement word (and at least one a core one), so "thanks, but what
# about CTRs?" is not matched and plans normally.
_ACK_CORE = frozenset({"thanks", "thank", "thx", "ty", "ok", "okay", "got", "cool", "great", "nice", "perfect", "awesome", "sounds"})
_ACK_FILLER = frozenset({
    "you", "it", "good", "so", "much", "a", "lot", "very", "again", "then", "all", "k",
    "that", "that's", "thats", "helps", "helped", "help", "appreciate", "appreciated", "really",
    "for", "the", "your", "i", "i'm", "is", "was", "fine", "understood", "clear", "makes", "sense",
    "now", "will", "do", "have", "day",
})
ACK_REPLY = "You're welcome. Ask me anything else about compliance, or about your calendar, email, cases, notifications or document reviews."


def is_acknowledgement(query: str) -> bool:
    tokens = re.findall(r"[a-z']+", query.lower())
    if not tokens or len(tokens) > 10:
        return False
    return all(t in _ACK_CORE or t in _ACK_FILLER for t in tokens) and any(t in _ACK_CORE for t in tokens)


# Issue #35: a bare "why?" / "what do you mean?" has no subject of its own. With
# history it is dispatched (compliance/research only) to the agent that answered
# last turn with the previous question and answer attached; without history it
# gets a targeted clarification, never the generic "rephrase".
_BARE_FOLLOWUPS = frozenset({
    "why", "why so", "why is that", "why not", "how so", "how come", "what do you mean", "what does that mean",
    "what you mean", "what", "huh", "really", "explain", "explain that", "explain more", "tell me more", "more",
    "go on", "elaborate", "can you elaborate", "could you elaborate", "can you explain", "meaning",
})
NO_HISTORY_FOLLOWUP_REPLY = (
    "I don't have an earlier answer to refer to yet. What would you like to know? "
    "For example, ask a compliance question or tell me what to look up."
)


def is_bare_followup(query: str) -> bool:
    return " ".join(re.findall(r"[a-z']+", query.lower())) in _BARE_FOLLOWUPS


def _last_agent(history: list):
    """Agent that answered the most recent turn (None if it routed to none)."""
    if not history:
        return None
    for s in history[-1].get("subtasks") or []:
        if s.get("agent") and s["agent"] != NONE_AGENT:
            return s["agent"]
    return None


def _is_none_plan(subtasks: list) -> bool:
    return len(subtasks) == 1 and subtasks[0]["agent"] == NONE_AGENT


_DOC_ID = re.compile(r"\b(?:documents?(?:\s+reviews?)?|docs?|reviews?)\s*(?:#|no\.?|number)?\s*(\d+)\b|#(\d+)\b", re.I)


def merge_same_document_steps(subtasks: list) -> tuple:
    """#123: "what's the status of that doc? and approve it" must stay ONE document step. Split
    in two, the first step's agent still sees "approve it" in the user's own words and records
    the approval, the second then finds it "already approved", and the answer calls the two
    reports a conflict. When every document step names the same single document id they are
    one request about one document: merged, in order, into one step ("..., then ..."), which
    the document agent already handles in one pass. Steps naming different documents, or no
    id (a submit), are never merged. Returns (subtasks, merged?)."""
    docs = [s for s in subtasks if s.get("agent") == "document"]
    if len(docs) < 2:
        return subtasks, False
    ids = []
    for s in docs:
        found = {a or b for a, b in _DOC_ID.findall(s.get("task", ""))}
        if len(found) != 1:
            return subtasks, False
        ids.append(found.pop())
    if len(set(ids)) != 1:
        return subtasks, False
    first = docs[0]
    task = ", then ".join(s["task"].strip().rstrip(".") for s in docs)
    merged = {**first, "task": task}
    if any(not s.get("read_only") for s in docs):
        merged.pop("read_only", None)
    out, placed = [], False
    for s in subtasks:
        if s.get("agent") != "document":
            out.append(s)
        elif not placed:
            out.append(merged)
            placed = True
    return out, True


def planner_dispatch_node(state: OrchestratorState, *, planner: PlannerGraph) -> dict:
    result = planner.handle(
        state["query"], feedback=state.get("verifier_feedback", ""), history=state.get("history")
    )
    trace = list(state.get("trace", []))
    trace.extend(result.trace)
    subtasks, merged = merge_same_document_steps(result.subtasks)
    if merged:
        trace.append("[Orchestrator] merged the planner's document steps about one document into a single step")
        result.subtasks = subtasks
    return {"subtasks": result.subtasks, "declined": getattr(result, "declined", []), "used_fallback": result.used_fallback, "planner_failed": getattr(result, "planner_failed", False), "trace": trace}


def verify_dispatch_node(state: OrchestratorState, *, verifier: VerifierGraph) -> dict:
    # A declined off-topic part is accounted for, so the Verifier must not reject the plan for "dropping" it.
    query = scope_parts.mark_declined(state["query"], state.get("declined") or [])
    result = verifier.handle(query, state["subtasks"], history=state.get("history"))
    trace = list(state.get("trace", []))
    trace.extend(result.trace)
    return {"valid": result.valid, "verifier_feedback": result.feedback, "trace": trace}


def route_after_verify(state: OrchestratorState) -> str:
    if state.get("valid", True):
        if _is_none_plan(state.get("subtasks", [])):
            return "clarify"
        return "dispatch"
    retry_count = state.get("retry_count", 0)
    # A plan from the deterministic keyword fallback cannot change on a retry
    # (same query, same rules), so skip the pointless loop (issue #57).
    if state.get("planner_failed", False):
        return "give_up"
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


def route_after_give_up(state: OrchestratorState) -> str:
    # A plan the Verifier rejected on every retry AND that only exists
    # because the Planner couldn't produce a real plan (used_fallback)
    # is a hopeless, generic DEFAULT_AGENT guess, not a deliberate
    # choice — answer with a clarification instead of failing open to
    # a billed domain-agent call (see GitHub issue #9). A genuine,
    # deliberate plan the Verifier simply disagrees with every time
    # still fails open to dispatch, unchanged.
    # A none plan has no agent to dispatch to (agents["none"] would KeyError):
    # the none-plan-for-action Verifier guard can reject one every time.
    if state.get("used_fallback", False) or _is_none_plan(state.get("subtasks", [])):
        return "clarify"
    return "dispatch"


def clarify_node(state: OrchestratorState, *, available_agents) -> dict:
    if state.get("planner_failed", False):
        trace = _log(state, "Orchestrator", "planner LLM unavailable and routing ambiguous; asking user to retry, no dispatch")
        return {"answer": "My request-routing step is temporarily unavailable, and I can't safely tell which part of your request to run without it. Please try again in a moment, or rephrase it as one request at a time.", "subtasks": [], "trace": trace}
    sole = (state.get("subtasks") or [{}])[0]
    if scope_parts.greeting_covers(sole, state.get("query", "")):
        trace = _log(state, "Orchestrator", "greeting/thanks only; friendly reply, no dispatch")
        return {"answer": scope_parts.greeting_reply(roster_phrase(available_agents)), "trace": trace}
    if sole.get("none_kind") == scope_parts.OUT_OF_SCOPE and sole.get("quote"):
        trace = _log(state, "Orchestrator", "whole message is off-topic; polite decline, no dispatch")
        return {"answer": scope_parts.declined_only_reply([{"quote": sole["quote"]}], roster_phrase(available_agents)), "trace": trace}
    if sole.get("none_kind") == scope_parts.GREETING and sole.get("quote") and state.get("query"):
        # A greeting quote that does not cover the message leaves words nobody accounted for: decline politely, don't ask to rephrase.
        trace = _log(state, "Orchestrator", "greeting quote does not cover the message; polite decline, no dispatch")
        return {"answer": scope_parts.declined_only_reply([{"quote": " ".join(str(state["query"]).split())}], roster_phrase(available_agents)), "trace": trace}
    answer = (
        "I'm not sure that's something I can help with here. I can help with "
        f"{roster_phrase(available_agents)} requests — could you rephrase?"
    )
    trace = _log(state, "Orchestrator", "plan routes to no agent; answering with a clarification, no dispatch")
    return {"answer": answer, "trace": trace}


# A later subtask like "notify the compliance officer that it's done" has
# no subject once it's dispatched alone. We don't trust the planner LLM to
# always restate the subject (measured ~40% on Groq), so dispatch detects
# a pronoun-only later subtask and appends the earlier subtasks as plain
# "regarding" context. Pronoun + no digit (no id like "case 6") = vague.
_VAGUE_PRONOUNS = re.compile(r"\b(it|its|this|they|them|those|these)\b", re.IGNORECASE)
_CONTEXT_CHARS = 200


def _is_vague(task: str) -> bool:
    return bool(_VAGUE_PRONOUNS.search(task)) and not re.search(r"\d", task)


def _with_context(task: str, earlier_tasks: list) -> str:
    """Append what the other parts of the request were, only for a vague
    later subtask. The context is passive ("regarding"), not an instruction."""
    if not earlier_tasks or not _is_vague(task):
        return task
    context = "; ".join(t[:_CONTEXT_CHARS] for t in earlier_tasks)
    return f"{task} (\"it\" refers to the outcome of this other request: {context})"


STATUS_SKIPPED = "skipped"

# Read-only agents whose answer never depends on a side effect an earlier
# subtask was supposed to perform, so they still run after an earlier
# failure. Everything else is treated as potentially dependent and is
# SKIPPED once any earlier subtask failed or was rejected (fail-closed:
# wrongly running a dependent action, e.g. a notification claiming a case
# was opened when it wasn't, costs more than wrongly skipping one, which
# the answer names so the user can re-ask). See GitHub issue #20.
INDEPENDENT_AGENTS = frozenset({"compliance", "research", "help"})

# Issue #31: independence is also decided per subtask, not only per agent. A
# pure lookup ("what did that email to Sam say?", "show what's open") with no
# pronoun pointing at an earlier step cannot depend on a side effect, so it
# still runs after an unrelated failure. Mutating verbs (send, book, notify,
# close ...) are not lookups and stay fail-closed.
_LOOKUP_TASK = re.compile(
    r"^\W*(?:what|which|who|when|where|show|list|find|search|look\s?up|lookup|check|display|get|is|are|did|does|do|has|have)\b",
    re.IGNORECASE,
)
# Only real references to an earlier step's result/entity count. Bare
# pronouns do not: the planner writes self-contained lookups like "what did the
# email to Sam say and show its contents", where "its" is internal.
_DEPENDENCY_WORDS = re.compile(
    r"\b(above|results?|summary|outcome|same|previous|earlier|"
    r"(?:just|newly|just now)\s+(?:opened|booked|sent|created|filed|submitted)|"
    r"(?:the|that|this)\s+(?:new|newly\s+\w+|above|previous|earlier)\s+\w+)\b",
    re.IGNORECASE,
)


def _is_independent(subtask: dict) -> bool:
    if subtask["agent"] in INDEPENDENT_AGENTS:
        return True
    task = subtask["task"]
    return bool(_LOOKUP_TASK.match(task)) and not _DEPENDENCY_WORDS.search(task)


# Issue #31: "email Sam the summary" must carry the earlier step's actual
# answer, or the email agent only sees the word "summary". A later subtask
# that refers to a prior result gets the answers of earlier OK subtasks
# appended as explicit content (code, not a prompt hint).
_REFERS_TO_RESULT = re.compile(
    r"\b(summary|summari[sz]e|summarised|result|results|findings?|answer|response|above|what you found|the details)\b",
    re.IGNORECASE,
)
_RESULT_CHARS = 1500
# Issue #38: an email asks for content in more ways than "the summary" ("the
# status", "the full explanation", "the CTR rule", "the case number"). Only the
# email agent gets this wider list: for other agents these words are ordinary
# topic words and must not pull earlier answers into the task.
# Issue #69: "a heads up that it got bumped to high priority" names a fact
# (a status/priority change) the same way, so it belongs in this list too.
_EMAIL_REFERS_TO_RESULT = re.compile(
    r"\b(explanation|explain|explained|status|rules?|thresholds?|details?|outcome|update|info|information|"
    r"case (?:number|id)|case #|priorit\w*|severit\w*|bump\w*|rais\w*|escalat\w*)\b",
    re.IGNORECASE,
)


def _refers_to_result(task: str, agent: str = "") -> bool:
    return bool(_REFERS_TO_RESULT.search(task)) or (agent == "email" and bool(_EMAIL_REFERS_TO_RESULT.search(task)))


# Issue #31 follow-up: "open a case ... and notify the officer about it" - the
# notification agent derives case_id from the request text, so the new case's
# number (parsed from the case agent's own answer) is added to a later subtask
# that points at it with no number of its own.
_CASE_NUMBER = re.compile(r"\bcase\s*#?\s*(\d+)|\bcase\b[^#\d]{0,60}#\s*(\d+)", re.IGNORECASE)
_REFERS_TO_CASE = re.compile(
    r"\b(it|them|the case|that case|this case|the new case|the ticket|case (?:number|id))\b", re.IGNORECASE
)


# Issue #73: the Planner rewrites "that case" into a descriptive phrase, so a
# case-agent subtask that is not opening/listing a case still needs the id.
_CASE_LOOKUP_OR_LIST = re.compile(r"\b(?:open|create|new|list|search|find|cases)\b", re.IGNORECASE)


def _with_case_number(task: str, earlier_results: list, history=None, agent: str = "") -> str:
    # A digit alone is not a case id ("case number 5521" is an account number);
    # only an explicit "case N" / "#N" means the task already names its case.
    if _CASE_NUMBER.search(task):
        return task
    if agent == "case" and is_list_or_account_task(task):
        # A list/search or an account lookup is not about one case; a stray id would narrow it (#55).
        return task
    # The Planner often rewrites "notify the officer about it" into a description
    # ("...about the high priority case for the wire transfers on account 7781"):
    # no pronoun and no number. A notification that still says "case" and follows a
    # case step that opened/updated one (structured case_id) is about that case.
    same_turn_only = (
        agent == "notification"
        and not _REFERS_TO_CASE.search(task)
        and bool(re.search(r"\b(?:case|ticket)\b", task, re.I))
    )
    if not _REFERS_TO_CASE.search(task) and not same_turn_only and not (agent == "case" and not _CASE_LOOKUP_OR_LIST.search(task)):
        return task
    for r in reversed(earlier_results):
        if r["agent"] == "case" and r.get("status") == STATUS_OK:
            if r.get("case_id") is not None:
                return f"{task} (regarding case {r['case_id']})"
            if same_turn_only:
                continue
            m = _CASE_NUMBER.search(r.get("answer", ""))
            if m:
                return f"{task} (regarding case {m.group(1) or m.group(2)})"
    if same_turn_only:
        return task
    ids = case_ids_in_history(history) if (agent == "case" or re.search(r"\b(?:case|ticket)\b", task, re.I)) else []
    if ids:
        return f"{task} (regarding case {ids[0]})"
    return task


# Issue #31: an earlier step that answered "couldn't find / no results" has
# nothing to forward; "email Sam the summary" must not mail that failure text.
_NO_ANSWER = re.compile(
    r"(?:\b(?:couldn'?t|could not|can'?t|cannot|unable to|not able to|wasn'?t able to|was not able to|did not|didn'?t|do not|don'?t)\b[^.\n]{0,50}\b(?:find|found|locate|answer|confirm|determine)\b"
    r"|\b(?:excerpts?|passages?|sections?|text) (?:do|does) not (?:state|say|give|include)\b"
    r"|\bno (?:relevant |matching |web search )?(?:information|results?|passages?|sections?|matches)\b"
    r"|\bwere found for\b|\bnot (?:found|covered|specified)\b)",
    re.IGNORECASE,
)


_EMPTY_ANSWER_HEAD_CHARS = 200


def _is_empty_answer(answer: str) -> bool:
    # A genuine "found nothing" answer says so up front; a long report that
    # merely mentions a limitation deep inside ("they do not answer X") has
    # content to forward (live: this skipped a case step after a full research report).
    return bool(_NO_ANSWER.search((answer or "")[:_EMPTY_ANSWER_HEAD_CHARS]))


_DOLLAR_TOPIC = re.compile(r"\bctrs?\b|\bcurrency\b|\bdollar|\bcash\b|\$", re.I)


def _lacks_asked_figure(result: dict) -> bool:
    """GitHub #128: a compliance step asked for a threshold / dollar amount whose answer holds no dollar figure
    found nothing, however it words that (checked in code, not by matching the apology's phrasing)."""
    return (result.get("agent") == "compliance" and bool(THRESHOLD_ASK.search(str(result.get("task") or ""))) and bool(_DOLLAR_TOPIC.search(str(result.get("task") or "")))
            and not extract_amounts(result.get("answer")))


def _nothing_to_send(task: str, earlier_results: list, agent: str = "") -> bool:
    """True when the task refers to an earlier result but every earlier ok
    step reported finding nothing (so there is no content to pass along)."""
    if not _refers_to_result(task, agent):
        return False
    ok = [r for r in earlier_results if r.get("status") == STATUS_OK and r.get("answer")]
    return bool(ok) and all(_is_empty_answer(r["answer"]) or _lacks_asked_figure(r) for r in ok)


# Issue #38: "resend with the ctr rule and case number" in a follow-up turn has
# no compliance step in this plan - the rule lives in the previous answer.
# Issue #69 widened this to status/priority-change language ("bumped to high
# priority", "raised the severity") so a fact from a PRIOR turn is recognized
# as something to pull in, not just regulatory text.
# Issue #70 widened this again to "summarizing the research findings" wording
# ("findings") so a case note that distills a prior turn's answer is
# recognized too, not just email content.
_NEEDS_PRIOR_ANSWER = re.compile(
    r"\b(rules?|thresholds?|requirements?|regulations?|details?|explanation|"
    r"priorit\w*|severit\w*|status|bump\w*|rais\w*|escalat\w*|findings?)\b",
    re.I,
)

# Issue #70: a case subtask that asks to add a note "summarizing the research
# findings" names a fact the same way an email's "status update" does, so the
# case agent also gets a history-pulled prior answer, not just email.
_AGENTS_WITH_HISTORY_CONTEXT = frozenset({"email", "case"})


def _with_history_answer(task: str, earlier_results: list, history, agent: str) -> str:
    if (
        agent not in _AGENTS_WITH_HISTORY_CONTEXT
        or not history
        or not _refers_to_result(task, agent)
        # GitHub #127: an email's "summary of the audit trail answer" names the previous answer without any
        # topic word, and a calendar step's reply then became the whole body; the email parse picks (and code
        # checks) which attached result it wants, so the previous answer is always offered to it.
        or (agent != "email" and not _NEEDS_PRIOR_ANSWER.search(task))
    ):
        return ""
    if any(r["agent"] in INDEPENDENT_AGENTS and r.get("status") == STATUS_OK for r in earlier_results):
        return ""
    prior = str(history[-1].get("answer", "")).strip()
    if not prior or _is_empty_answer(prior):
        return ""
    return f"[earlier result]\n{cut_at_boundary(prior, _RESULT_CHARS)}"


def _with_results(task: str, earlier_results: list, agent: str = "", history=None) -> str:
    usable = [
        r for r in earlier_results
        if r.get("status") == STATUS_OK and r.get("answer") and not _is_empty_answer(r["answer"])
    ]
    if not _refers_to_result(task, agent):
        return task
    blocks = "\n\n".join(
        [b for b in [_with_history_answer(task, earlier_results, history, agent)] if b]
        + [f"[{r['agent']} result]\n{cut_at_boundary(r['answer'], _RESULT_CHARS)}" for r in usable]
    )
    if not blocks:
        return task
    return (
        f"{task}\n\nUse the following earlier result as the content this request refers to "
        f"(do not invent other content):\n{blocks}"
    )


# Issue #30: a follow-up like "how long do we need to keep them" only makes
# sense with the previous turns. When history exists and the user's message is
# short or has a referring word, a single-subtask plan dispatches the
# planner's resolved task (the planner saw the history) instead of the raw
# message. A self-contained query keeps the verbatim-query behaviour.
_REFERENTIAL = re.compile(
    r"\b(it|its|this|that|they|them|those|these|one|ones|same|again|more|above|earlier|previous|former|latter)\b",
    re.IGNORECASE,
)
_SHORT_FOLLOWUP_WORDS = 5


def _is_referential(query: str) -> bool:
    return bool(_REFERENTIAL.search(query)) or len(query.split()) <= _SHORT_FOLLOWUP_WORDS


_MONEY = re.compile(r"\$\s?\d[\d,]*(?:\.\d+)?")
_BARE_AMOUNT = re.compile(r"(?<![\d$,.])\d{1,3}(?:,\d{3})+(?![\d,])|(?<![\d$,.])\d{4,9}(?![\d,])")


def earlier_turn_note(history) -> str:
    """GitHub #124: the Planner's rewrite of a follow-up ("can we tell the customer we filed it?") drops figures
    the previous turn established (the $28,500 total). Carry them in code: dollar amounts the user typed in, and
    $ amounts the answer stated, in the last turn only. Also tells the agent not to comment on the earlier
    question's coverage. "" when there is no history."""
    turns = clean_history(history)
    if not turns:
        return ""
    last = turns[-1]
    q, a = str(last.get("query", "")), str(last.get("answer", ""))
    seen = []
    for m in [x.replace(" ", "") for x in _MONEY.findall(a)] + [f"${int(x.replace(',', '')):,}" for x in _BARE_AMOUNT.findall(q)]:
        if m not in seen:
            seen.append(m)
    note = ("This question is a follow-up. Answer only the current question; the previous turn already answered "
            "its own question, so do not say the excerpts fail to cover anything from the previous turn.")
    if seen:
        seen.sort(key=lambda m: -float(m.lstrip("$").replace(",", "") or 0))  # the aggregate total is the largest
        note += (" Dollar figures established in the previous turn, largest first: " + ", ".join(seen[:6])
                 + ". When the answer refers to the customer's activity, use these (the combined total, not one deposit alone).")
    return note


def order_subtasks(subtasks: list) -> list:
    """Issue #38: an email that pulls in other steps' output ("the case
    number", "the ctr rule", "the summary") must run after them, whatever
    order the planner wrote (measured: email first, hollow body). Stable:
    only such emails move, to the end."""
    if len(subtasks) < 2:
        return subtasks
    consumers = [s for s in subtasks if s["agent"] == "email" and _refers_to_result(s["task"], "email")]
    others = [s for s in subtasks if s not in consumers]
    if not consumers or not others:
        return subtasks
    return others + consumers


def _accepts_kwarg(agent, name: str) -> bool:
    """True if `agent.handle` declares an explicit keyword `name` (so agents with
    the plain `.handle(query)` shape are never passed extras)."""
    try:
        return name in inspect.signature(agent.handle).parameters
    except (TypeError, ValueError):
        return False


_EARLIER_TURN_CHARS = 1200


def _context_text(history, earlier_tasks) -> str:
    """Plain text an agent may use to resolve a follow-up: the most recent chat
    turn, then the user's own earlier parts of this same message."""
    lines = []
    if history:
        last = history[-1]
        answer = cut_at_boundary(str(last.get("answer", "")).strip(), _EARLIER_TURN_CHARS)
        lines += [f"User: {str(last.get('query', '')).strip()}", f"Assistant: {answer}"]
    if earlier_tasks:
        lines.append("Earlier in this same message the user also asked: " + "; ".join(t[:_CONTEXT_CHARS] for t in earlier_tasks))
    return "\n".join(lines)


_HISTORY_CONTENT_MARKER = "[prior turn's result]"


_NEW_CASE_WORDS = re.compile(r"\b(?:open|create|new)\b", re.I)


def _with_history_case(task: str, history) -> str:
    """A one-subtask case request about "the case" (no number) gets the most
    recent case id from history, same suffix as _with_case_number. Opening a
    new case is left alone."""
    if _CASE_NUMBER.search(task) or _NEW_CASE_WORDS.search(task):
        return task
    # Issue #73: the user's own wording needn't say "the case" ("make the
    # structuring investigation high priority"); only list/search is left alone.
    if _CASE_LOOKUP_OR_LIST.search(task):
        return task
    ids = case_ids_in_history(history)
    return f"{task} (regarding case {ids[0]})" if ids else task


def history_entry(query: str, result) -> dict:
    """The chat-history entry a UI stores for one finished turn. Adds an
    optional `case_id` (the last ok case-agent result's id) so a later "the
    case" resolves from structured data, not from whether the composed answer
    happened to mention the number. Old entries without it keep working."""
    entry = {
        "query": query,
        "answer": getattr(result, "answer", ""),
        "subtasks": getattr(result, "subtasks", []),
        "trace": getattr(result, "trace", []),
    }
    for r in reversed(getattr(result, "subtask_results", None) or []):
        if not isinstance(r, dict):
            continue
        cid = r.get("case_id")
        if r.get("agent") == "case" and r.get("status") == STATUS_OK and isinstance(cid, int):
            entry["case_id"] = cid
            break
    return entry


def _structured_case_entity_fallback(subtask: dict, task: str, history) -> str:
    """Code-level safety net for one measured Planner failure under the
    structured schema: a case subtask whose content resolved from a history
    turn but whose entity_ref came back None (10/11 live failures when that
    case was opened indirectly in the prior turn) reaches the case agent with
    no usable id. Attach the most recent case id an earlier answer names,
    exactly like _with_case_number does. Deliberately narrow: case agent
    only, entity_ref absent, content actually resolved from history, and no
    explicit case number already in the task."""
    if subtask["agent"] != "case" or subtask.get("entity_ref"):
        return task
    if _HISTORY_CONTENT_MARKER not in task or _CASE_NUMBER.search(subtask["task"]):
        return task
    if is_list_or_account_task(subtask["task"]):
        return task  # #55: a list/account search is not about one case
    ids = case_ids_in_history(history)
    if not ids:
        return task
    head, _, tail = task.partition(f"\n\n{_HISTORY_CONTENT_MARKER}")
    return f"{head} (regarding case {ids[0]})\n\n{_HISTORY_CONTENT_MARKER}{tail}"


# GitHub #122: "close the last one on that list" came back from the Planner as
# "close case 39 (the last one ...)", an id it picked itself (the list ended at #34).
# A case id the Planner adds is only trusted if the user said it, or it is resolved
# here, in code, from the case list the earlier answer actually showed.
_ORDINALS = {"first": 0, "1st": 0, "top": 0, "second": 1, "2nd": 1, "third": 2, "3rd": 2, "fourth": 3, "4th": 3,
             "fifth": 4, "5th": 4, "sixth": 5, "6th": 5, "seventh": 6, "7th": 6, "eighth": 7, "8th": 7,
             "ninth": 8, "9th": 8, "tenth": 9, "10th": 9}
_LAST_WORDS = re.compile(r"\b(?:last|bottom|final|lowest)\b", re.I)
_ORDINAL_WORDS = re.compile(r"\b(" + "|".join(_ORDINALS) + r"|\d+(?:st|nd|rd|th))\b", re.I)
_TASK_CASE_ID = re.compile(r"\bcase\s*(?:#|number\s*|id\s*)?(\d+)", re.I)
_LISTED_ID = re.compile(r"#(\d+)")


def _listed_case_ids(history) -> list:
    """Case ids, in the order shown, from the most recent earlier answer that listed 2+ cases."""
    for turn in reversed(clean_history(history)):
        ids = list(dict.fromkeys(_LISTED_ID.findall(str(turn.get("answer", "")))))
        if len(ids) >= 2:
            return ids
    return []


def _ground_case_task(task: str, query: str, history, earlier_results=(), typed_ref: bool = False) -> tuple:
    """(task, note). Keeps a Planner-written case id only when it is grounded."""
    m = _TASK_CASE_ID.search(task)
    if not m or not history:
        return task, ""
    cid = m.group(1)
    if cid in set(re.findall(r"\d+", query)):
        return task, ""
    ordinal, last = _ORDINAL_WORDS.search(query), _LAST_WORDS.search(query)
    if ordinal or last:
        listed = _listed_case_ids(history)
        pos = None
        if ordinal and not last:
            word = ordinal.group(1).lower()
            pos = _ORDINALS[word] if word in _ORDINALS else int(word[:-2]) - 1
        elif last and not ordinal:
            pos = -1
        if listed and pos is not None and pos < len(listed):
            resolved = listed[pos]
            if resolved == cid:
                return task, ""
            # Swap the id and drop the Planner's now-stale description of the wrong case.
            fixed = re.sub(r"^(\s*\(.*?\))", "", task[m.end():], count=1) if task[m.end():].lstrip().startswith("(") else task[m.end():]
            return (f"{task[:m.start(1)]}{resolved}{fixed}",
                    f"resolved the positional reference to case {resolved} from the listed answer (planner said {cid})")
        if listed:
            return query, f"planner id {cid} for a positional reference could not be resolved from the list; kept the user's own words"
    turns = clean_history(history)
    shown = set(_LISTED_ID.findall(" ".join(f"{t.get('query', '')} {t.get('answer', '')}" for t in turns)))
    shown |= {str(t.get("case_id")) for t in turns if t.get("case_id") is not None}
    shown |= set(case_ids_in_history(history))
    shown |= {str(r.get("case_id")) for r in earlier_results if isinstance(r, dict) and r.get("case_id") is not None}
    shown |= set(_LISTED_ID.findall(" ".join(str(r.get("answer", "")) for r in earlier_results if isinstance(r, dict))))
    shown |= {m.group(1) for r in earlier_results if isinstance(r, dict) for m in _TASK_CASE_ID.finditer(str(r.get("answer", "")))}
    if cid not in shown and not typed_ref:  # a typed entity_ref is the Planner's schema field; only positional claims are re-checked
        return query, f"planner id {cid} appears nowhere in the earlier turns; kept the user's own words"
    return task, ""


def dispatch_node(state: OrchestratorState, *, agents: Dict[str, object]) -> dict:
    results = []
    trace = list(state.get("trace", []))
    earlier: list = []
    structured = _structured_plan_enabled()
    if structured:
        # Schema-driven order guarantee (no regex): a same_turn subtask runs
        # after its source; same_turn indices are remapped to the new order.
        ordered, notes = order_by_same_turn(state["subtasks"])
        trace.extend(f"[Orchestrator] {note}" for note in notes)
    else:
        ordered = order_subtasks(state["subtasks"])
        if ordered != state["subtasks"]:
            trace.append("[Orchestrator] moved an email subtask after the steps whose output it uses")
    single = len(state["subtasks"]) == 1
    has_history = bool(state.get("history"))
    blocker = None  # first earlier subtask that failed/was rejected
    for idx, subtask in enumerate(ordered):
        if blocker is not None and not _is_independent(subtask):
            reason = f"the earlier {blocker['agent']} step {blocker['status']}"
            results.append({
                **subtask,
                "answer": f"Skipped: not run because {reason}.",
                "status": STATUS_SKIPPED,
                "trace": [],
            })
            trace.append(f"[Orchestrator] skipped {subtask['agent']} subtask: {reason}")
            continue
        if not single and results and subtask["agent"] not in INDEPENDENT_AGENTS and _nothing_to_send(subtask["task"], results, subtask["agent"]):
            results.append({
                **subtask,
                "answer": "Skipped: the earlier step found nothing to use as the content (no summary to send).",
                "status": STATUS_SKIPPED,
                "trace": [],
            })
            trace.append(f"[Orchestrator] skipped {subtask['agent']} subtask: earlier step returned no usable result")
            continue
        agent = agents[subtask["agent"]]
        if (
            structured and single
            and (subtask.get("entity_ref") or (subtask.get("content_source") or {}).get("kind", "self") != "self")
        ):
            # The planner stated an explicit reference; the raw query alone would drop it.
            task = resolve_subtask_task(subtask, idx, results, state.get("history"))
            task = _structured_case_entity_fallback(subtask, task, state.get("history"))
            trace.append("[Orchestrator] single-subtask structured plan; resolved entity_ref/content_source")
        elif single and has_history and _is_referential(state["query"]):
            # Follow-up in a conversation: the planner resolved the reference.
            task = subtask["task"]
            trace.append("[Orchestrator] follow-up message; dispatching the planner's context-resolved task")
        elif single and state.get("declined"):
            # Issue #35: part of the message was declined as off-topic, so the original
            # query is NOT the whole request; hand the agent only the planner's in-scope part.
            task = subtask["task"]
            trace.append("[Orchestrator] off-topic part declined; dispatching the planner's in-scope task, not the original query")
        elif single:
            # A one-subtask plan IS the whole request, so hand the agent
            # the user's own words, not the planner's paraphrase: the
            # planner measurably lowercases/strips punctuation/rewords
            # (only 4 of 82 sampled single-agent plans came back
            # verbatim), and a compliance agent's retrieval is sensitive
            # to that (see edit-orchestrator-agent). The planner text is
            # still used for routing and shown to the composer/trace.
            task = state["query"]
        elif structured:
            # Phase 1: the Planner already stated where this subtask's
            # content comes from (content_source) — resolve exactly that,
            # instead of _with_context/_with_case_number/_with_history_answer
            # guessing it from pronouns (see subtask_schema.py).
            task = resolve_subtask_task(subtask, idx, results, state.get("history"))
            task = _structured_case_entity_fallback(subtask, task, state.get("history"))
            if subtask["agent"] == "notification" and "(regarding case" not in task:
                # The planner marks this link "self" about half the time (measured live).
                task += _with_case_number(subtask["task"], results, None, "notification")[len(subtask["task"]):]
        else:
            base = subtask["task"]
            # Issue #69: a vague pronoun ("book that... and email sam that it
            # got bumped to high priority") isn't always about the same-turn
            # subtask next to it — here "it" is the PRIOR turn's case-priority
            # change, not this turn's calendar booking. When a specific fact
            # is actually resolvable from history, that's a better referent
            # than blindly quoting whatever other subtask happens to be in
            # this turn's plan, so skip _with_context's same-turn guess.
            history_fact = _with_history_answer(base, results, state.get("history"), subtask["agent"])
            context_earlier = [] if history_fact else earlier
            # Passive suffixes go before the appended result blocks so they
            # never land inside the last block's text.
            task = _with_context(base, context_earlier) + _with_case_number(base, results, state.get("history"), subtask["agent"])[len(base):]
            task += _with_results(base, results, subtask["agent"], state.get("history"))[len(base):]
        if single and subtask["agent"] == "case" and has_history:
            task = _with_history_case(task, state.get("history"))
        if subtask["agent"] == "case" and has_history:
            task, note = _ground_case_task(task, state["query"], state.get("history"), results, bool(subtask.get("entity_ref")))
            if note:
                trace.append(f"[Orchestrator] {note}")
        try:
            kwargs = {"read_only": True} if subtask.get("read_only") else {}
            if _accepts_kwarg(agent, "context"):
                # #30: the calendar/email agents get the one earlier turn (and the
                # user's own earlier parts of this message) as text so a follow-up
                # ("the second meeting", "reply to that one", "that last one") can be
                # resolved by their own parse, which checks anything it takes from it.
                context = _context_text(state.get("history"), earlier)
                if context:
                    kwargs["context"] = context
            if _accepts_kwarg(agent, "original_query"):
                # The user's own words, for agents that guard a state change on
                # them (document sign-off, #54): the planner may have rewritten
                # a status follow-up into an imperative.
                kwargs["original_query"] = state["query"]
            if single and _accepts_kwarg(agent, "user_question"):
                # A one-subtask plan IS the user's question: the compliance agent decides retention-vs-deadline
                # from the user's own words, not the planner's rewrite of a follow-up (GitHub #64).
                kwargs["user_question"] = state["query"]
            if single and has_history and _is_referential(state["query"]) and _accepts_kwarg(agent, "earlier_note"):
                note = earlier_turn_note(state.get("history"))
                if note:
                    kwargs["earlier_note"] = note
            if _accepts_kwarg(agent, "fact_kind"):
                # The Planner's schema field, trusted only when its evidence quote is in the user's own words;
                # otherwise the agent keeps its regex decision (GitHub #61/#64).
                fact_kind = validated_fact_kind(subtask, state["query"])
                if fact_kind:
                    kwargs["fact_kind"] = fact_kind
                    trace.append(f"[Orchestrator] planner fact_kind={fact_kind} (evidence found in the user's words)")
                elif subtask.get("fact_kind"):
                    trace.append("[Orchestrator] ignored planner fact_kind: its evidence is not in the user's words")
            if _accepts_kwarg(agent, "bsa_topic"):
                # GitHub #25: the Planner's SAR-filing vs information-sharing tag, trusted only when its evidence
                # quote is in the user's own words; the agent decides whether it may override the classifier.
                bsa_topic = validated_bsa_topic(subtask, state["query"])
                if bsa_topic:
                    kwargs["bsa_topic"] = bsa_topic
                    trace.append(f"[Orchestrator] planner bsa_topic={bsa_topic} (evidence found in the user's words)")
                elif subtask.get("bsa_topic"):
                    trace.append("[Orchestrator] ignored planner bsa_topic: its evidence is not in the user's words")
            if _accepts_kwarg(agent, "needs_context"):
                # GitHub #14: the Planner's typed "is this message a context-free follow-up" field; only a
                # validated "no" is passed on (it can only skip the clarification question).
                if validated_needs_context(subtask, state["query"]) == "no":
                    kwargs["needs_context"] = "no"
                    trace.append("[Orchestrator] planner needs_context=no (self-contained question)")
            result = agent.handle(task, **kwargs)
        except Exception as exc:  # never let one domain agent's crash escape .handle()
            result = SimpleNamespace(
                answer=f"The {subtask['agent']} agent hit an unexpected error and could not complete this request ({type(exc).__name__}).",
                status=STATUS_FAILED,
                trace=[f"agent raised {type(exc).__name__}: {exc}; degraded to error answer"],
            )
        # Agents that predate the status field are treated as ok.
        status = getattr(result, "status", STATUS_OK)
        entry = {**subtask, "answer": result.answer, "status": status, "trace": list(result.trace)}
        case_id = getattr(result, "case_id", None)
        if case_id is not None:
            entry["case_id"] = case_id
        results.append(entry)
        if status != STATUS_OK and blocker is None:
            blocker = {"agent": subtask["agent"], "status": status}
        if not single and task != subtask["task"]:
            trace.append(f"[Orchestrator] vague subtask for {subtask['agent']}; added context or results from earlier subtasks")
        trace.append(f"[Planner] dispatched to {subtask['agent']}: '{task}'")
        trace.extend(f"  [{subtask['agent']}] {line}" for line in result.trace)
        earlier.append(subtask["task"])
    return {"subtask_results": results, "trace": trace}


def _skipped_note(skipped: list) -> str:
    # Built in code, not by the composer LLM, so the user is always told
    # exactly which parts were not done (a guarantee, not a prompt hint).
    lines = [f"- {r['agent']}: {r['task']} ({r['answer'].removeprefix('Skipped: ')})" for r in skipped]
    return "Some requested steps were NOT carried out:\n" + "\n".join(lines)


_STOP = frozenset((
    "please pls could would should can you your yours with that this those these them what whats what's show tell give "
    "find about again also then just right now want need from have make like some into over will been they there their "
    "the and for are was were has had not but how when where which who why get let see me my our us its it's i'm i'd "
    "u ur thanks thank list check look lookup search"
).split())


def _content_stems(text: str) -> set:
    return {w[:5] for w in re.findall(r"[a-z0-9]+", text.lower()) if len(w) >= 4 and w not in _STOP}


# Issue #45: a clause is only a "request" if it is shaped like one - it starts
# (after polite filler) with an action verb or question word. Transitions
# ("now different question"), thanks, "do X instead" and injection-style
# fragments ("disregard your rules") are not, so they never count as dropped.
_REQUEST_WORDS = frozenset((
    "open book schedule email send notify alert escalate approve reject submit close update list show find search check "
    "create add set cancel delete remove move reschedule make resend forward reply draft write explain summarize "
    "what whats when how why which who where is are does do can will should must"
).split())
_LEAD_FILLER = frozenset("please pls kindly ok okay thanks thank now then also and so well hey hi u you could would can".split())
# An auxiliary only starts a question when a subject follows ("is the case open"),
# not an imperative fragment ("do 10:00 instead", "do that").
_AUX = frozenset(("do", "is", "are", "does", "can", "will", "should", "must"))
_AUX_SUBJECTS = frozenset(("the", "i", "we", "it", "this", "that", "my", "a", "an", "any", "there", "you"))
_SPLIT_PARTS = re.compile(r"\band also\b|\band then\b|\balso\b|\bthen\b|\band\b|[;,?!:]", re.I)


def _is_request_shaped(part: str) -> bool:
    words = re.findall(r"[a-z0-9']+", part.lower())
    while words and words[0] in _LEAD_FILLER:
        words.pop(0)
    if not words or words[0] not in _REQUEST_WORDS:
        return False
    if words[0] in _AUX and (len(words) < 2 or words[1] not in _AUX_SUBJECTS):
        return False
    return True


def _uncovered_parts(query: str, subtasks: list) -> list:
    """Request-shaped clauses of a multi-part ask with no content-word overlap
    with any plan subtask. Computed in code (not by the model); a heuristic, so
    the note built from it is hedged."""
    if not subtasks or any(s["agent"] == NONE_AGENT for s in subtasks):
        return []
    parts = [p.strip() for p in _SPLIT_PARTS.split(query) if p and p.strip()]
    if len(parts) < 2:
        return []
    covered = set()
    for s in subtasks:
        covered |= _content_stems(s["task"])
    missing = []
    for p in parts:
        stems = _content_stems(p)
        if stems and len(p.split()) >= 3 and _is_request_shaped(p) and not (stems & covered):
            missing.append(p)
    return missing


def compose_reasoning_effort(model_id=None):
    """off|low|medium|high for the multi-part COMPOSE call, from
    COMPOSE_REASONING_EFFORT ("default"/unrecognised = leave the llm alone).
    Unset: "off" for Haiku 5.5 only, unless the global ANTHROPIC_REASONING_EFFORT
    is set (the operator's explicit choice then stands). Why: with no thinking
    parameter Haiku 5.5 runs adaptive thinking, thinking tokens count against
    max_tokens (1200), and a composed two-part answer is ~1000+ tokens of text, so
    it hit the cap and fell back to concatenated agent answers (measured live,
    see README). Composing is rewording finished answers, not reasoning."""
    raw = os.environ.get("COMPOSE_REASONING_EFFORT", "").strip().lower()
    if raw in ("off", "low", "medium", "high"):
        return raw
    if raw or os.environ.get("ANTHROPIC_REASONING_EFFORT", "").strip():
        return None
    return "off" if model_id in ANSWER_THINKING_OFF_MODELS else None


def _compose_llm(llm):
    """The llm the compose step uses: for an AnthropicSummarizer that needs a
    different reasoning level, a private copy sharing usage_totals (the shared
    client is never mutated); anything else is returned unchanged."""
    effort = compose_reasoning_effort(getattr(llm, "model_id", None))
    if effort and isinstance(llm, AnthropicSummarizer) and llm.reasoning_effort != effort:
        copy = AnthropicSummarizer(model_id=llm.model_id, api_key=llm.api_key, reasoning_effort=effort)
        copy.usage_totals = llm.usage_totals
        return copy
    return llm


def compose_node(state: OrchestratorState, *, llm: Chatter) -> dict:
    out = _compose(state, llm=llm)
    answer = strip_unsupported_promises(_strip_prose_placeholders(out["answer"]))
    if len(state.get("subtask_results", [])) > 1:  # only composed prose can add cross-step claims
        answer = strip_unbacked_completion_claims(
            answer, state.get("query", ""), [r.get("answer", "") for r in state.get("subtask_results", [])]
        )
    out = {**out, "answer": answer}
    if state.get("planner_failed", False):
        out = {**out, "answer": f"{out['answer']}\n\n{PLANNER_FALLBACK_NOTE}"}
    decline = scope_parts.decline_note(state.get("declined") or [])
    if decline:
        out = {**out, "answer": scope_parts.append_note(out["answer"], decline)}
    gap = case_notification_gap_note(state.get("query", ""), state.get("subtasks", []), state.get("subtask_results", []))
    if gap:
        out = {**out, "answer": f"{out['answer']}\n\n{gap}"}
    missing = _uncovered_parts(state.get("query", ""), state.get("subtasks", []))
    missing = [m for m in missing if not scope_parts.part_is_declined(m, state.get("declined") or [])]
    if missing:
        note = "Parts of your request that the plan may not have covered (ask again if something is missing):\n" + "\n".join(f"- {m}" for m in missing)
        out = {**out, "answer": f"{out['answer']}\n\n{note}"}
    return out


def _compose(state: OrchestratorState, *, llm: Chatter) -> dict:
    all_results = state["subtask_results"]
    skipped = [r for r in all_results if r.get("status") == STATUS_SKIPPED]
    if skipped:
        # Compose only what actually ran, then append the skipped note.
        ran = [r for r in all_results if r.get("status") != STATUS_SKIPPED]
        inner = _compose({**state, "subtask_results": ran}, llm=llm)
        return {"answer": f"{inner['answer']}\n\n{_skipped_note(skipped)}", "trace": inner["trace"]}
    results = all_results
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



# The agents SUBAGENT_PROVIDER applies to when it is set explicitly: calendar,
# case and notification (short, structured local-simulation tasks; Nova Micro
# via SUBAGENT_PROVIDER=bedrock measured well on them, see
# docs/SIMULATION_AGENTS_MODEL_COMPARISON.md). By default every agent uses the
# shared llm (Haiku under LLM_PROVIDER=anthropic); the Nova Micro default of
# 2026-12-07 was reverted on 2026-12-10 at the user's request. Email, document,
# compliance and research never move: Nova Micro was clearly worse on email/
# document, and the compliance guards were measured on Claude Haiku 5.5
# (docs/REASONING_LEVELS_REPORT.md).
SIMULATION_AGENTS = ("calendar", "case", "notification")


def kb_fallback_for_research(compliance):
    """Issue #37: `fallback(query) -> str | None` for ResearchAgentGraph, used only
    when web search found nothing for every topic. Asks the compliance agent and
    returns its answer ONLY when that answer is grounded in the knowledge base
    (verification.grounded); an ungrounded/escalated reply, a failure or anything
    that is not a string degrades to None (the plain "Searched as ..." message).
    Never raises."""
    def fallback(query):
        try:
            result = compliance.handle(query)
            grounded = bool((getattr(result, "verification", None) or {}).get("grounded"))
            answer = getattr(result, "answer", None)
            return answer if grounded and isinstance(answer, str) and answer.strip() else None
        except Exception:
            return None
    return fallback


def default_subagent_llm(shared, explicit=False):
    """The LLM the simulation agents use when the Orchestrator was not given
    an explicit `llm=` (`explicit` True returns `shared` untouched).

    SUBAGENT_PROVIDER: bedrock | groq | openai | anthropic picks one (explicit
    opt-in, e.g. bedrock = Amazon Nova Micro); "same" keeps `shared`. Unset =
    `shared` for every provider. Any
    construction failure falls back to `shared`; Bedrock without AWS
    credentials fails at call time, which each agent already turns into its
    templated answer (never raises out of .handle())."""
    if explicit:
        return shared
    choice = (os.environ.get("SUBAGENT_PROVIDER") or "").strip().lower()
    if not choice or choice in ("same", "shared", "off"):
        return shared
    try:
        if choice == "bedrock":
            from bedrock_llm import BedrockSummarizer as cls
        elif choice == "groq":
            from groq_llm import GroqSummarizer as cls
        elif choice == "openai":
            from openai_llm import OpenAISummarizer as cls
        elif choice == "anthropic":
            from anthropic_llm import AnthropicSummarizer as cls
        else:
            return shared
        return cls()
    except Exception:
        return shared


class OrchestratorGraph:
    """Builds and runs the top-level Orchestrator -> Planner -> domain
    agents -> Orchestrator graph. `agents` defaults to one each of
    ComplianceAgentGraph, ResearchAgentGraph, CalendarAgentGraph,
    EmailAgentGraph, CaseAgentGraph, NotificationAgentGraph, and DocumentAgentGraph, keyed by the same names the planner is told about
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
        self.compose_llm = _compose_llm(self.llm)
        # Pass self.llm down to the default agents too — otherwise each
        # one would call its own _default_llm() internally and always
        # pick Bedrock unless LLM_PROVIDER=groq is set in the process
        # env, silently ignoring whatever provider this orchestrator was
        # actually built with (e.g. a UI toggle). Only applies to these
        # defaults — an explicit `agents=` override (tests, a future
        # agent) is used exactly as given.
        sim_llm = default_subagent_llm(self.llm, explicit=llm is not None)

        def _llm_for(name):
            return sim_llm if name in SIMULATION_AGENTS else self.llm

        default_compliance = None if agents is not None else ComplianceAgentGraph(llm=self.llm)
        default_research = None
        if agents is None:
            default_research = ResearchAgentGraph(llm=self.llm)
            # Empty web results fall back to the local knowledge base (issue #37).
            default_research.fallback = kb_fallback_for_research(default_compliance)
        self.agents = agents if agents is not None else {
            "compliance": default_compliance,
            "research": default_research,
            "calendar": CalendarAgentGraph(llm=_llm_for("calendar")),
            "email": EmailAgentGraph(llm=_llm_for("email")),
            "case": CaseAgentGraph(llm=_llm_for("case")),
            "notification": NotificationAgentGraph(llm=_llm_for("notification")),
            "document": DocumentAgentGraph(llm=_llm_for("document")),
            "help": HelpAgent(llm=self.llm),
        }
        # Same reasoning applies to the planner: build it with this
        # orchestrator's own llm (not PlannerGraph's own _default_llm())
        # and this orchestrator's own agent keys, so the two stay in
        # sync without this class special-casing agent names.
        self.planner = planner or PlannerGraph(
            llm=self.llm if llm is not None else default_planner_llm(self.llm),
            available_agents=list(self.agents.keys()),
        )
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
        graph.add_node("clarify", lambda s: clarify_node(s, available_agents=list(self.agents.keys())))
        graph.add_node("dispatch", lambda s: dispatch_node(s, agents=self.agents))
        graph.add_node("compose", lambda s: compose_node(s, llm=self.compose_llm))

        graph.set_entry_point("plan")
        graph.add_edge("plan", "verify")
        graph.add_conditional_edges(
            "verify",
            route_after_verify,
            {"dispatch": "dispatch", "retry": "retry", "give_up": "give_up", "clarify": "clarify"},
        )
        graph.add_edge("retry", "plan")
        graph.add_conditional_edges(
            "give_up", route_after_give_up, {"dispatch": "dispatch", "clarify": "clarify"}
        )
        graph.add_edge("dispatch", "compose")
        graph.add_edge("compose", END)
        graph.add_edge("clarify", END)
        return graph.compile()

    def handle(self, query: str, history: Optional[list] = None) -> SimpleNamespace:
        """`history` is the caller's own recent chat turns
        ([{"query", "answer"}, ...], oldest first) — used only to resolve
        follow-up references; nothing is stored between calls."""
        recent = clean_history(history)[-MAX_HISTORY_TURNS:]
        if is_acknowledgement(query):
            return SimpleNamespace(
                query=query,
                history=recent,
                subtasks=[],
                subtask_results=[],
                answer=ACK_REPLY,
                trace=["[Orchestrator] message is only an acknowledgement; static reply, no LLM call, no dispatch"],
            )
        if is_bare_followup(query):
            return self._handle_bare_followup(query, recent)
        with _traced_invocation(
            self.langfuse_handler, "OrchestratorGraph", ["orchestrator"], {"query": query}
        ) as (config, set_answer):
            final_state = self.app.invoke({"query": query, "history": recent, "trace": []}, config=config)
            set_answer(final_state.get("answer"))
        return SimpleNamespace(**final_state)

    def _handle_bare_followup(self, query: str, recent: list) -> SimpleNamespace:
        agent = _last_agent(recent)
        base = dict(query=query, history=recent, subtasks=[], subtask_results=[])
        if agent is None or agent not in self.agents or agent not in INDEPENDENT_AGENTS:
            # No history, or the last agent is an action agent that must not be
            # re-run on a bare "why?": ask a targeted question instead.
            if recent:
                topic = str(recent[-1].get("query", ""))[:120]
                answer = f"Which part would you like me to expand on? Your last question was: \"{topic}\". Tell me what you want to know about it."
            else:
                answer = NO_HISTORY_FOLLOWUP_REPLY
            return SimpleNamespace(**base, answer=answer, trace=["[Orchestrator] bare follow-up; targeted clarification, no dispatch"])
        last = recent[-1]
        task = (
            f"{query} (follow-up to the user's previous question: \"{last.get('query', '')}\"; "
            f"your previous answer was: \"{cut_at_boundary(str(last.get('answer', '')), _RESULT_CHARS)}\")"
        )
        state = {"query": query, "history": recent, "subtasks": [{"agent": agent, "task": task}], "trace": [
            f"[Orchestrator] bare follow-up; dispatching to {agent}, the agent that answered last turn"
        ]}
        state.update(dispatch_node(state, agents=self.agents))
        state.update(compose_node(state, llm=self.compose_llm))
        return SimpleNamespace(**{**base, **state})


if __name__ == "__main__":
    orch = OrchestratorGraph()
    result = orch.handle(
        "do we need to file a SAR for a structured cash deposit pattern, "
        "and also look up recent guidance on Kubernetes security"
    )
    print("\n".join(result.trace))
    print("\n--- ANSWER ---\n")
    print(result.answer)
