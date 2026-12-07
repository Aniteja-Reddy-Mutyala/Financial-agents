"""Case/Ticket agent — a sixth, fully independent domain agent alongside
agents.py's ComplianceAgentGraph, research_agent.py's
ResearchAgentGraph, calendar_agent.py's CalendarAgentGraph, and
email_agent.py's EmailAgentGraph (see .claude/skills/edit-case-agent).
Scope confirmed with the user before this was built: a
**local-simulation** case tracker (src/case_store.py — JSON-file-backed,
no real case-management system) for BSA/AML SAR-style compliance case
tracking with an **open/update/search/list** capability.

Given a request like "open a high priority BSA case for structuring on
account 1234", "escalate case 3 and note it was referred to the
compliance officer", "search cases for structuring", or "list open
cases", it classifies the intent and extracts the fields in one LLM
call, acts on CaseStore, and synthesizes a natural reply.

Graph shape:

    parse_request --[open]----> open_case ---[ok]---> synthesize --> END
    parse_request --[update]--> update_case --[ok]---> synthesize --> END
    parse_request --[search]--> search_cases -[ok]---> synthesize --> END
    parse_request --[list]----> list_cases --[ok]---> synthesize --> END
    parse_request --[parse failed / unknown intent]--> parse_error --> END
    (any case-touching node, on a corrupted/unreadable store) --[store error]--> store_error --> END

An `update` naming a case id that doesn't exist is NOT a store error —
it's a normal, well-formed outcome ("rejected") that still goes through
synthesize, so the user is told which id was wrong.

Deliberately does NOT share the other agents' state or node functions,
but DOES share agent_common.py's default_llm()/log_step()/Langfuse
helpers and the `.chat()` method BedrockSummarizer/GroqSummarizer
already expose.
"""
import json
import re
from types import SimpleNamespace
from typing import List, Optional, TypedDict, Union

from langgraph.graph import END, StateGraph

from agent_common import STATUS_FAILED, STATUS_OK
from agent_common import default_llm as _default_llm
from agent_common import get_langfuse_handler as _get_langfuse_handler
from agent_common import log_step as _log
from agent_common import strip_count_claims as _strip_count_claims
from agent_common import traced_invocation as _traced_invocation
from bedrock_llm import BedrockSummarizer, BedrockUnavailable
from case_prompts import (
    CASE_SYNTHESIS_SYSTEM_PROMPT,
    PARSE_REQUEST_SYSTEM_PROMPT,
    build_parse_request_message,
    build_synthesis_message,
)
from case_store import (
    VALID_DOMAINS,
    VALID_PRIORITIES,
    VALID_STATUSES,
    CaseStore,
    CaseStoreError,
)
from groq_llm import GroqSummarizer, GroqUnavailable
from openai_llm import OpenAISummarizer, OpenAIUnavailable
from anthropic_llm import AnthropicSummarizer, AnthropicUnavailable

Chatter = Union[BedrockSummarizer, GroqSummarizer, OpenAISummarizer, AnthropicSummarizer]
ChatterUnavailable = (BedrockUnavailable, GroqUnavailable, OpenAIUnavailable, AnthropicUnavailable)
# A corrupted/unreadable data/cases.json (OSError, bad JSON) or a
# malformed store request (CaseStoreError) — degrade to a static answer,
# never crash .handle(). Same convention as email_agent.py.
StoreUnavailable = (OSError, json.JSONDecodeError, CaseStoreError)

VALID_INTENTS = {"open", "update", "search", "list"}

# How many cases a list/search reply shows. The store is asked for everything
# so the reply can say "showing N of M" instead of silently dropping the rest.
MAX_LISTED = 10

# Keyword -> domain, applied in code when the model leaves an "open" request's
# domain as "other"/unset (models often did for structuring/SAR cases). Only a
# single unambiguous domain wins; a request matching several stays "other".
DOMAIN_CUES = {
    "bsa_aml": re.compile(
        r"\b(structuring|structured deposits?|smurfing|layering|sars?|suspicious activity|money laundering|"
        r"laundering|aml|bsa|ctr|kyc|ofac|sanctions?|currency transaction|"
        r"wire transfers?|shell (compan(y|ies)|entit(y|ies)|corporations?)|cash[- ]intensive|"
        r"high[- ]risk (jurisdictions?|countr(y|ies))|correspondent banking)\b",
        re.IGNORECASE,
    ),
    "hipaa": re.compile(r"\b(hipaa|phi|protected health|patient (records?|data)|privacy rule)\b", re.IGNORECASE),
    "fda": re.compile(r"\b(fda|21 cfr|part 11|electronic (records?|signatures?)|e-?records?)\b", re.IGNORECASE),
    "sox": re.compile(r"\b(sox|sarbanes|internal controls?|financial reporting)\b", re.IGNORECASE),
}


def _derive_domain(*texts) -> Optional[str]:
    """The one compliance domain whose keywords appear in `texts`, else None."""
    text = " ".join(t for t in texts if t)
    hits = [d for d, rx in DOMAIN_CUES.items() if rx.search(text)]
    return hits[0] if len(hits) == 1 else None


# Priority/status a list/search request names in plain words (#49: the model
# parse sometimes dropped "high priority", leaking medium cases). Exactly one
# distinct level wins; none or several keep the model's parse.
_PRIORITY_CUES = {
    "high": re.compile(r"\b(high[- ]?priority|priority[: ]+high|urgent|critical)\b", re.IGNORECASE),
    "medium": re.compile(r"\b(medium|normal)[- ]?priority\b|\bpriority[: ]+medium\b", re.IGNORECASE),
    "low": re.compile(r"\b(low[- ]?priority|priority[: ]+low)\b", re.IGNORECASE),
}
_STATUS_CUES = {
    "open": re.compile(r"\bopen\b", re.IGNORECASE),
    "in_review": re.compile(r"\bin[ _-]review\b", re.IGNORECASE),
    "escalated": re.compile(r"\bescalated\b", re.IGNORECASE),
    "closed": re.compile(r"\b(closed|resolved)\b", re.IGNORECASE),
}


def _derive_one(cues: dict, request: str) -> Optional[str]:
    hits = [k for k, rx in cues.items() if rx.search(request)]
    return hits[0] if len(hits) == 1 else None


class CaseState(TypedDict, total=False):
    request: str
    parsed: dict
    result: dict
    answer: str
    status: str
    trace: List[str]


# --- Node functions ---------------------------------------------------------


def _clean(value, valid: set):
    """Normalizes an optional enum-like field: the valid value if it is
    one, else None (the LLM returns "" for "not specified")."""
    return value if value in valid else None


def parse_request_node(state: CaseState, *, llm: Chatter) -> dict:
    try:
        raw = llm.chat(PARSE_REQUEST_SYSTEM_PROMPT, build_parse_request_message(state["request"]))
        parsed = json.loads(raw)
        intent = parsed.get("intent")
        if intent not in VALID_INTENTS:
            raise ValueError(f"malformed parse result: {parsed!r}")
        if intent == "open" and not (parsed.get("title") or "").strip():
            raise ValueError(f"'open' request had no title: {parsed!r}")
        if intent == "update":
            try:
                parsed["case_id"] = int(parsed.get("case_id"))
            except (TypeError, ValueError):
                raise ValueError(f"'update' request named no case id: {parsed!r}")
            has_change = (
                _clean(parsed.get("status"), VALID_STATUSES)
                or _clean(parsed.get("priority"), VALID_PRIORITIES)
                or (parsed.get("note") or "").strip()
            )
            if not has_change:
                raise ValueError(f"'update' request changed nothing: {parsed!r}")
    except (BedrockUnavailable, GroqUnavailable, OpenAIUnavailable, AnthropicUnavailable, ValueError, json.JSONDecodeError, AttributeError) as exc:
        # Nothing structured to route on — covers both "the LLM call
        # itself failed" and "it returned something we can't act on."
        parsed = {"intent": "unavailable", "error": str(exc)}
        trace = _log(state, "CaseOrchestrator", f"parse failed ({exc})")
        return {"parsed": parsed, "trace": trace}

    parsed["title"] = (parsed.get("title") or "").strip()
    parsed["description"] = parsed.get("description") or ""
    parsed["note"] = (parsed.get("note") or "").strip()
    parsed["query"] = parsed.get("query") or ""
    # Only an "open" request has a domain — defaulting it to "other" for
    # update/search/list too leaked a meaningless value into the synthesis
    # message, and the model narrated it ("under the 'other' domain").
    domain = _clean(parsed.get("domain"), VALID_DOMAINS)
    if intent == "open":
        if domain in (None, "other"):
            derived = _derive_domain(parsed["title"], parsed["description"], state["request"])
            if derived:
                domain = derived
        parsed["domain"] = domain or "other"
    else:
        parsed["domain"] = None
    # None = "not specified". For "open", priority defaults to medium
    # in open_case_node; for "update"/"list"/"search" it's a filter/
    # change only if the request actually named one.
    parsed["priority"] = _clean(parsed.get("priority"), VALID_PRIORITIES)
    parsed["status"] = _clean(parsed.get("status"), VALID_STATUSES)
    notes = []
    if intent in ("list", "search"):
        # Code guarantee (#49): the request's own wording decides the filters.
        for field, cues in (("priority", _PRIORITY_CUES), ("status", _STATUS_CUES)):
            derived = _derive_one(cues, state["request"])
            if derived and derived != parsed[field]:
                notes.append(f"{field} filter set to {derived!r} from the request wording (model said {parsed[field]!r})")
                parsed[field] = derived
    trace = _log(state, "CaseOrchestrator", f"parsed -> {parsed}")
    for note in notes:
        trace = _log({"trace": trace}, "CaseOrchestrator", note)
    return {"parsed": parsed, "trace": trace}


def route_after_parse(state: CaseState) -> str:
    intent = state["parsed"].get("intent")
    if intent in VALID_INTENTS:
        return intent
    return "parse_error"


def parse_error_node(state: CaseState) -> dict:
    error = state["parsed"].get("error", "unknown")
    # The raw parse error (it can embed the whole parsed dict) goes to the
    # trace only, not the user-facing answer.
    answer = (
        "I couldn't understand that case request well enough to act on it. "
        "Could you rephrase it — a title for a new case, or a case number and "
        "what to change for an update? You can also ask me to search or list cases."
    )
    trace = _log(state, "CaseSummarizer", f"parse error ({error}) — static fallback answer")
    return {"answer": answer, "status": STATUS_FAILED, "trace": trace}


def store_error_node(state: CaseState) -> dict:
    error = state["result"].get("error", "unknown")
    answer = (
        "I couldn't reach the local case tracker, so I can't open or look up cases right now "
        f"(reason: {error}). Please try again in a moment."
    )
    trace = _log(state, "CaseSummarizer", "case store error — static fallback answer")
    return {"answer": answer, "status": STATUS_FAILED, "trace": trace}


def route_after_store_op(state: CaseState) -> str:
    return "store_error" if "error" in state["result"] else "synthesize"


def open_case_node(state: CaseState, *, case_store: CaseStore) -> dict:
    p = state["parsed"]
    try:
        case = case_store.create_case(p["title"], p["description"], p["domain"], p["priority"] or "medium")
    except StoreUnavailable as exc:
        trace = _log(state, "CaseSummarizer", f"case store unavailable ({exc})")
        return {"result": {"error": str(exc)}, "trace": trace}
    trace = _log(state, "CaseSummarizer", f"opened case: {case}")
    return {"result": {"opened_case": case}, "trace": trace}


def update_case_node(state: CaseState, *, case_store: CaseStore) -> dict:
    p = state["parsed"]
    try:
        case = case_store.update_case(p["case_id"], status=p["status"], priority=p["priority"], note=p["note"])
    except (OSError, json.JSONDecodeError) as exc:
        trace = _log(state, "CaseSummarizer", f"case store unavailable ({exc})")
        return {"result": {"error": str(exc)}, "trace": trace}
    except CaseStoreError as exc:
        # A well-formed request the store can't honor (e.g. no such case
        # id) — a normal outcome, not an outage; synthesize explains it.
        trace = _log(state, "CaseSummarizer", f"update rejected ({exc})")
        return {"result": {"rejected": str(exc)}, "trace": trace}
    trace = _log(state, "CaseSummarizer", f"updated case: {case}")
    return {"result": {"updated_case": case}, "trace": trace}


def _capped(cases: list) -> dict:
    """The first MAX_LISTED cases plus the true total, so a reply can say
    "showing N of M" when the list was cut."""
    return {"cases": cases[:MAX_LISTED], "total": len(cases)}


def _by_priority(cases: list, priority: Optional[str]) -> list:
    """A priority the request named is a filter applied in code (#49)."""
    return [c for c in cases if c["priority"] == priority] if priority else cases


def _truncation_notice(result: dict) -> str:
    total, shown = result.get("total", 0), len(result.get("cases", []))
    if total > shown:
        return f"(Showing {shown} of {total} matching cases — narrow by status or a search term to see the rest.)"
    return ""


def search_cases_node(state: CaseState, *, case_store: CaseStore) -> dict:
    p = state["parsed"]
    status = p["status"]
    try:
        cases = case_store.search_cases(p["query"], status=status, limit=None)
        if not cases and status:
            # A status the parser inferred from words like "what's open" must
            # not hide a case in another status (#31): widen to all statuses.
            cases = case_store.search_cases(p["query"], status=None, limit=None)
            if cases:
                status = None
        cases = _by_priority(cases, p["priority"])
    except StoreUnavailable as exc:
        trace = _log(state, "CaseRetriever", f"case store unavailable ({exc})")
        return {"result": {"error": str(exc)}, "trace": trace}
    trace = _log(state, "CaseRetriever", f"found {len(cases)} case(s) matching {p['query']!r} (status: {status or 'all'})")
    return {"result": {"query": p["query"], "status": status, "priority": p["priority"], **_capped(cases)}, "trace": trace}


def list_cases_node(state: CaseState, *, case_store: CaseStore) -> dict:
    p = state["parsed"]
    try:
        cases = _by_priority(case_store.list_cases(status=p["status"], limit=None), p["priority"])
    except StoreUnavailable as exc:
        trace = _log(state, "CaseRetriever", f"case store unavailable ({exc})")
        return {"result": {"error": str(exc)}, "trace": trace}
    trace = _log(state, "CaseRetriever", f"found {len(cases)} case(s)")
    return {"result": {"status": p["status"], "priority": p["priority"], **_capped(cases)}, "trace": trace}


def _case_line(c: dict) -> str:
    return f"  • #{c['id']} [{c['status']}, {c['priority']}, {c['domain']}] {c['title']}"


def _template_draft(state: CaseState) -> str:
    """Non-LLM fallback — branches on which structured result field is
    present, same "render the structured data directly" pattern as the
    other agents' _template_draft."""
    result = state.get("result", {})
    lines = []
    if "opened_case" in result:
        c = result["opened_case"]
        lines.append(f"Opened case #{c['id']}: '{c['title']}' ({c['domain']}, {c['priority']} priority).")
    elif "updated_case" in result:
        c = result["updated_case"]
        lines.append(f"Updated case #{c['id']} '{c['title']}' — now {c['status']}, {c['priority']} priority.")
        if c["notes"]:
            lines.append(f"  Latest note: {c['notes'][-1]['text']}")
    elif "rejected" in result:
        lines.append(f"Couldn't update that case: {result['rejected']}.")
    elif "cases" in result:
        scope = f" with status '{result['status']}'" if result.get("status") else ""
        if "query" in result and not result.get("status"):
            scope = " (searched all statuses)"
        if not result["cases"]:
            if "query" in result:
                lines.append(f"No cases{scope} matching '{result['query']}'.")
            else:
                lines.append(f"No cases{scope}.")
        else:
            lines.append(f"Cases{scope}:")
            lines.extend(_case_line(c) for c in result["cases"])
            if _truncation_notice(result):
                lines.append(_truncation_notice(result))
    else:
        lines.append("Nothing to report.")
    lines.append("(Local demo case tracker — not connected to a real case management system.)")
    return "\n".join(lines)


def synthesize_node(state: CaseState, *, llm: Chatter) -> dict:
    try:
        answer = llm.chat(CASE_SYNTHESIS_SYSTEM_PROMPT, build_synthesis_message(state["parsed"], state["result"]))
        trace = _log(state, "CaseSummarizer", f"generated via {llm.model_id}")
        # Code guarantee (#34, #49): a count line comes from the filtered list,
        # never from the model - stripped from every answer path.
        answer = _strip_count_claims(answer)
        if "cases" in state["result"]:
            notice = _truncation_notice(state["result"])
            if notice:
                answer = f"{answer}\n{notice}".strip()
    except ChatterUnavailable as exc:
        answer = _template_draft(state)
        trace = _log(state, "CaseSummarizer", f"LLM unavailable ({exc}); using template fallback")
    return {"answer": answer, "trace": trace}


def _case_id(state: dict) -> Optional[int]:
    """Id of the case this call created or updated, else None (read by the
    orchestrator to link a notification to the case)."""
    result = state.get("result") or {}
    case = result.get("opened_case") or result.get("updated_case")
    return case["id"] if case else None


class CaseAgentGraph:
    def __init__(self, llm: Optional[Chatter] = None, case_store: Optional[CaseStore] = None):
        self.llm = llm or _default_llm()
        self.case_store = case_store or CaseStore()
        self.langfuse_handler = _get_langfuse_handler()
        self.app = self._build_graph()

    def _build_graph(self):
        graph = StateGraph(CaseState)
        graph.add_node("parse_request", lambda s: parse_request_node(s, llm=self.llm))
        graph.add_node("parse_error", parse_error_node)
        graph.add_node("store_error", store_error_node)
        graph.add_node("open", lambda s: open_case_node(s, case_store=self.case_store))
        graph.add_node("update", lambda s: update_case_node(s, case_store=self.case_store))
        graph.add_node("search", lambda s: search_cases_node(s, case_store=self.case_store))
        graph.add_node("list", lambda s: list_cases_node(s, case_store=self.case_store))
        graph.add_node("synthesize", lambda s: synthesize_node(s, llm=self.llm))

        graph.set_entry_point("parse_request")
        graph.add_conditional_edges(
            "parse_request",
            route_after_parse,
            {"open": "open", "update": "update", "search": "search", "list": "list", "parse_error": "parse_error"},
        )
        graph.add_edge("parse_error", END)
        graph.add_edge("store_error", END)
        for node in ("open", "update", "search", "list"):
            graph.add_conditional_edges(
                node, route_after_store_op, {"synthesize": "synthesize", "store_error": "store_error"}
            )
        graph.add_edge("synthesize", END)
        return graph.compile()

    def handle(self, request: str) -> SimpleNamespace:
        with _traced_invocation(
            self.langfuse_handler, "CaseAgentGraph", ["case"], {"request": request}
        ) as (config, set_answer):
            final_state = self.app.invoke({"request": request, "trace": []}, config=config)
            set_answer(final_state.get("answer"))
        return SimpleNamespace(**{"status": STATUS_OK, "case_id": _case_id(final_state), **final_state})


if __name__ == "__main__":
    agent = CaseAgentGraph()
    result = agent.handle("open a high priority BSA case for structuring on account 1234")
    print("\n".join(result.trace))
    print("\n--- ANSWER ---\n")
    print(result.answer)
