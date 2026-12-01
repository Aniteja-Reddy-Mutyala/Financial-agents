"""Notification/Escalation agent — a seventh, fully independent domain
agent alongside agents.py's ComplianceAgentGraph, research_agent.py's
ResearchAgentGraph, calendar_agent.py's CalendarAgentGraph,
email_agent.py's EmailAgentGraph, and case_agent.py's CaseAgentGraph
(see .claude/skills/edit-notification-agent). Scope: a
**local-simulation** notification log (src/notification_store.py —
JSON-file-backed, no real email/SMS/pager) that routes a flagged item to
a *simulated* compliance officer by severity, with a
**send/acknowledge/search/list** capability.

Given a request like "notify the compliance officer about the
structuring pattern on case 1, it's urgent", "acknowledge notification
2", "search notifications for structuring", or "list unacknowledged
notifications", it classifies the intent and extracts the fields in one
LLM call, acts on NotificationStore, and synthesizes a natural reply.
With no recipient named, a notification is routed by severity (low ->
Compliance Analyst, medium -> Compliance Manager, high -> Chief
Compliance Officer; see notification_store.SEVERITY_ROUTING).

Graph shape:

    parse_request --[send]------> send ------[ok]--> synthesize --> END
    parse_request --[acknowledge]-> acknowledge -[ok]-> synthesize --> END
    parse_request --[search]----> search -----[ok]--> synthesize --> END
    parse_request --[list]------> list -------[ok]--> synthesize --> END
    parse_request --[parse failed / unknown intent]--> parse_error --> END
    (any store-touching node, on a corrupted/unreadable store) --[store error]--> store_error --> END

An `acknowledge` naming a notification id that doesn't exist is NOT a
store error — it's a normal, well-formed outcome ("rejected") that still
goes through synthesize, so the user is told which id was wrong (same
asymmetry as case_agent.update_case_node).

Deliberately does NOT share the other agents' state or node functions,
but DOES share agent_common.py's default_llm()/log_step()/Langfuse
helpers and the `.chat()` method BedrockSummarizer/GroqSummarizer
already expose.
"""
import json
import re
from pathlib import Path
from types import SimpleNamespace
from typing import List, Optional, TypedDict, Union

from langgraph.graph import END, StateGraph

from agent_common import default_llm as _default_llm
from agent_common import get_langfuse_handler as _get_langfuse_handler
from agent_common import log_step as _log
from agent_common import traced_invocation as _traced_invocation
from bedrock_llm import BedrockSummarizer, BedrockUnavailable
from groq_llm import GroqSummarizer, GroqUnavailable
from notification_prompts import (
    NOTIFICATION_SYNTHESIS_SYSTEM_PROMPT,
    PARSE_REQUEST_SYSTEM_PROMPT,
    build_parse_request_message,
    build_synthesis_message,
)
from case_store import DEFAULT_STORE_PATH as DEFAULT_CASE_STORE_PATH
from case_store import CaseStore, CaseStoreError
from notification_store import (
    RECIPIENT_DEFAULT_SEVERITY,
    VALID_SEVERITIES,
    VALID_STATUSES,
    NotificationStore,
    NotificationStoreError,
    normalize_recipient,
)

Chatter = Union[BedrockSummarizer, GroqSummarizer]
ChatterUnavailable = (BedrockUnavailable, GroqUnavailable)
# A corrupted/unreadable data/notifications.json (OSError, bad JSON) or a
# malformed store request (NotificationStoreError) — degrade to a static
# answer, never crash .handle(). Same convention as case_agent.py.
StoreUnavailable = (OSError, json.JSONDecodeError, NotificationStoreError)

VALID_INTENTS = {"send", "acknowledge", "search", "list"}

# Words that actually state a severity. Some models (e.g. Nova) fill in
# "medium" even when the request names none, which then overrides the
# recipient's own default level — so a parsed severity is only trusted if
# the request text contains one of these. A dropped severity just falls
# back to the recipient's level, a mild outcome, so the list errs wide.
SEVERITY_CUES = re.compile(
    r"\b(low|medium|moderate|high|urgent(ly)?|critical(ly)?|asap|immediate(ly)?|emergency|severe|serious|"
    r"minor|routine|important|priority|heads[- ]?up|fyi|right away)\b",
    re.IGNORECASE,
)


class NotificationState(TypedDict, total=False):
    request: str
    parsed: dict
    result: dict
    answer: str
    trace: List[str]


# --- Node functions ---------------------------------------------------------


def _clean(value, valid: set):
    """Normalizes an optional enum-like field: the valid value if it is
    one, else None (the LLM returns "" for "not specified")."""
    return value if value in valid else None


def _optional_int(value):
    """int(value), or None if it isn't int-coercible (an optional id)."""
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def parse_request_node(state: NotificationState, *, llm: Chatter) -> dict:
    try:
        raw = llm.chat(PARSE_REQUEST_SYSTEM_PROMPT, build_parse_request_message(state["request"]))
        parsed = json.loads(raw)
        intent = parsed.get("intent")
        if intent not in VALID_INTENTS:
            raise ValueError(f"malformed parse result: {parsed!r}")
        if intent == "send" and not (parsed.get("subject") or "").strip():
            raise ValueError(f"'send' request had no subject: {parsed!r}")
        if intent == "acknowledge":
            try:
                parsed["notification_id"] = int(parsed.get("notification_id"))
            except (TypeError, ValueError):
                raise ValueError(f"'acknowledge' request named no notification id: {parsed!r}")
    except (BedrockUnavailable, GroqUnavailable, ValueError, json.JSONDecodeError, AttributeError) as exc:
        # Nothing structured to route on — covers both "the LLM call
        # itself failed" and "it returned something we can't act on."
        parsed = {"intent": "unavailable", "error": str(exc)}
        trace = _log(state, "NotificationOrchestrator", f"parse failed ({exc})")
        return {"parsed": parsed, "trace": trace}

    parsed["subject"] = (parsed.get("subject") or "").strip()
    parsed["body"] = parsed.get("body") or ""
    parsed["query"] = parsed.get("query") or ""
    # None = "not specified". For "send", send_node picks the severity
    # (recipient's level, else medium) and a missing recipient means "route by severity"; for
    # "list"/"search" they're filters only if the request named one.
    parsed["severity"] = _clean(parsed.get("severity"), VALID_SEVERITIES)
    ignored_severity = None
    if parsed["severity"] and not SEVERITY_CUES.search(state["request"]):
        # Parsed severity isn't backed by anything the user said.
        ignored_severity, parsed["severity"] = parsed["severity"], None
    parsed["status"] = _clean(parsed.get("status"), VALID_STATUSES)
    parsed["recipient"] = normalize_recipient(parsed.get("recipient"))
    parsed["case_id"] = _optional_int(parsed.get("case_id"))
    trace = _log(state, "NotificationOrchestrator", f"parsed -> {parsed}")
    if ignored_severity:
        trace = _log({"trace": trace}, "NotificationOrchestrator", f"ignored unstated severity {ignored_severity!r}")
    return {"parsed": parsed, "trace": trace}


def route_after_parse(state: NotificationState) -> str:
    intent = state["parsed"].get("intent")
    if intent in VALID_INTENTS:
        return intent
    return "parse_error"


def parse_error_node(state: NotificationState) -> dict:
    # The raw parse error (it can embed the whole parsed dict) goes to the
    # trace only, not the user-facing answer.
    error = state["parsed"].get("error", "unknown")
    answer = (
        "I couldn't understand that notification request well enough to act on it. "
        "Could you rephrase it — what to notify a compliance officer about, or a "
        "notification number to acknowledge? You can also ask me to search or list "
        "notifications."
    )
    trace = _log(state, "NotificationSummarizer", f"parse error ({error}) — static fallback answer")
    return {"answer": answer, "trace": trace}


def store_error_node(state: NotificationState) -> dict:
    error = state["result"].get("error", "unknown")
    answer = (
        "I couldn't reach the local notification log, so I can't send or look up notifications right now "
        f"(reason: {error}). Please try again in a moment."
    )
    trace = _log(state, "NotificationSummarizer", "notification store error — static fallback answer")
    return {"answer": answer, "trace": trace}


def route_after_store_op(state: NotificationState) -> str:
    return "store_error" if "error" in state["result"] else "synthesize"


def _case_warning(case_id, case_store: Optional[CaseStore]) -> Optional[str]:
    """Best-effort check that `case_id` exists in the Case store: a warning
    string if it definitely doesn't, else None. Never raises and never
    creates data/cases.json — with no injected store, the default one is
    used only if its file already exists. Any store trouble (OSError, bad
    JSON, bad shape) means "no check", not a failed send."""
    if case_id is None:
        return None
    try:
        if case_store is None:
            if not Path(DEFAULT_CASE_STORE_PATH).exists():
                return None
            case_store = CaseStore(DEFAULT_CASE_STORE_PATH)
        case_store.get_case(case_id)
    except CaseStoreError:
        return f"no case with id {case_id}"
    except (OSError, ValueError, KeyError, TypeError):
        return None
    return None


def send_node(
    state: NotificationState, *, notification_store: NotificationStore, case_store: Optional[CaseStore] = None
) -> dict:
    p = state["parsed"]
    # Severity: an explicit one wins; else the named recipient's own level;
    # "medium" only when neither was given.
    severity = p["severity"] or RECIPIENT_DEFAULT_SEVERITY.get(p["recipient"], "medium")
    try:
        notification = notification_store.create_notification(
            p["subject"], p["body"], severity, recipient=p["recipient"], case_id=p["case_id"]
        )
    except StoreUnavailable as exc:
        trace = _log(state, "NotificationSummarizer", f"notification store unavailable ({exc})")
        return {"result": {"error": str(exc)}, "trace": trace}
    result = {"sent_notification": notification}
    warning = _case_warning(p["case_id"], case_store)
    if warning:
        result["case_warning"] = warning
    trace = _log(state, "NotificationSummarizer", f"sent notification: {notification}")
    if warning:
        trace = _log({"trace": trace}, "NotificationSummarizer", f"case warning: {warning}")
    return {"result": result, "trace": trace}


def acknowledge_node(state: NotificationState, *, notification_store: NotificationStore) -> dict:
    p = state["parsed"]
    try:
        notification = notification_store.acknowledge_notification(p["notification_id"])
    except (OSError, json.JSONDecodeError) as exc:
        trace = _log(state, "NotificationSummarizer", f"notification store unavailable ({exc})")
        return {"result": {"error": str(exc)}, "trace": trace}
    except NotificationStoreError as exc:
        # A well-formed request the store can't honor (e.g. no such
        # notification id) — a normal outcome, not an outage.
        trace = _log(state, "NotificationSummarizer", f"acknowledge rejected ({exc})")
        return {"result": {"rejected": str(exc)}, "trace": trace}
    trace = _log(state, "NotificationSummarizer", f"acknowledged notification: {notification}")
    return {"result": {"acknowledged_notification": notification}, "trace": trace}


def search_node(state: NotificationState, *, notification_store: NotificationStore) -> dict:
    p = state["parsed"]
    try:
        notifications = notification_store.search_notifications(
            p["query"], status=p["status"], recipient=p["recipient"]
        )
    except StoreUnavailable as exc:
        trace = _log(state, "NotificationRetriever", f"notification store unavailable ({exc})")
        return {"result": {"error": str(exc)}, "trace": trace}
    trace = _log(state, "NotificationRetriever", f"found {len(notifications)} notification(s) matching {p['query']!r}")
    return {
        "result": {
            "query": p["query"],
            "status": p["status"],
            "recipient": p["recipient"],
            "notifications": notifications,
        },
        "trace": trace,
    }


def list_node(state: NotificationState, *, notification_store: NotificationStore) -> dict:
    p = state["parsed"]
    try:
        notifications = notification_store.list_notifications(status=p["status"], recipient=p["recipient"])
    except StoreUnavailable as exc:
        trace = _log(state, "NotificationRetriever", f"notification store unavailable ({exc})")
        return {"result": {"error": str(exc)}, "trace": trace}
    trace = _log(state, "NotificationRetriever", f"found {len(notifications)} notification(s)")
    return {
        "result": {"status": p["status"], "recipient": p["recipient"], "notifications": notifications},
        "trace": trace,
    }


def _notification_line(n: dict) -> str:
    case = f", case #{n['case_id']}" if n.get("case_id") else ""
    return f"  • #{n['id']} [{n['status']}, {n['severity']}{case}] to {n['recipient']}: {n['subject']}"


def _template_draft(state: NotificationState) -> str:
    """Non-LLM fallback — branches on which structured result field is
    present, same "render the structured data directly" pattern as the
    other agents' _template_draft."""
    result = state.get("result", {})
    lines = []
    if "sent_notification" in result:
        n = result["sent_notification"]
        lines.append(
            f"Sent notification #{n['id']} ('{n['subject']}', {n['severity']} severity) to {n['recipient']}."
        )
        if result.get("case_warning"):
            lines.append(f"Warning: {result['case_warning']} (the notification was still sent).")
    elif "acknowledged_notification" in result:
        n = result["acknowledged_notification"]
        lines.append(f"Notification #{n['id']} ('{n['subject']}') is acknowledged by {n['recipient']}.")
    elif "rejected" in result:
        lines.append(f"Couldn't acknowledge that notification: {result['rejected']}.")
    elif "notifications" in result:
        scope = ""
        if result.get("status"):
            scope += f" with status '{result['status']}'"
        if result.get("recipient"):
            scope += f" to {result['recipient']}"
        if not result["notifications"]:
            if "query" in result:
                lines.append(f"No notifications{scope} matching '{result['query']}'.")
            else:
                lines.append(f"No notifications{scope}.")
        else:
            lines.append(f"Notifications{scope}:")
            lines.extend(_notification_line(n) for n in result["notifications"])
    else:
        lines.append("Nothing to report.")
    lines.append("(Local demo notification log — nothing was delivered to a real person.)")
    return "\n".join(lines)


_WARNING_WORDS = ("no case", "not exist", "doesn't exist", "does not", "not found", "couldn't find", "no such")


def _mentions_warning(answer: str) -> bool:
    """Whether the model's reply already tells the user the case is missing."""
    lowered = answer.lower().replace("’", "'")
    return any(w in lowered for w in _WARNING_WORDS)


def _insert_before_disclaimer(answer: str, note: str) -> str:
    """Puts `note` ahead of the closing "local demo ..." line when the reply
    ends with one, else at the end."""
    lines = answer.rstrip().split("\n")
    # Only a line that IS the disclaimer counts — one that merely contains
    # it (the model often ends a paragraph with it) must stay in place.
    if lines[-1].strip().lower().lstrip("(").startswith(("local demo", "this is a local demo")):
        return "\n".join(lines[:-1] + [note, lines[-1]])
    return answer.rstrip() + "\n" + note


def synthesize_node(state: NotificationState, *, llm: Chatter) -> dict:
    try:
        answer = llm.chat(
            NOTIFICATION_SYNTHESIS_SYSTEM_PROMPT, build_synthesis_message(state["parsed"], state["result"])
        )
        trace = _log(state, "NotificationSummarizer", f"generated via {llm.model_id}")
        # The model is asked to mention a case_warning but doesn't reliably
        # (Nova dropped it on live Bedrock) — the user must always see it.
        warning = state["result"].get("case_warning")
        if warning and not _mentions_warning(answer):
            answer = _insert_before_disclaimer(answer, f"Note: {warning} — the notification was still sent.")
    except ChatterUnavailable as exc:
        answer = _template_draft(state)
        trace = _log(state, "NotificationSummarizer", f"LLM unavailable ({exc}); using template fallback")
    return {"answer": answer, "trace": trace}


class NotificationAgentGraph:
    def __init__(
        self,
        llm: Optional[Chatter] = None,
        notification_store: Optional[NotificationStore] = None,
        case_store: Optional[CaseStore] = None,
    ):
        self.llm = llm or _default_llm()
        self.notification_store = notification_store or NotificationStore()
        # Only used for the best-effort case-id check on "send"; None means
        # "the default Case store if its file already exists, else no check".
        self.case_store = case_store
        self.langfuse_handler = _get_langfuse_handler()
        self.app = self._build_graph()

    def _build_graph(self):
        graph = StateGraph(NotificationState)
        store = self.notification_store
        graph.add_node("parse_request", lambda s: parse_request_node(s, llm=self.llm))
        graph.add_node("parse_error", parse_error_node)
        graph.add_node("store_error", store_error_node)
        graph.add_node("send", lambda s: send_node(s, notification_store=store, case_store=self.case_store))
        graph.add_node("acknowledge", lambda s: acknowledge_node(s, notification_store=store))
        graph.add_node("search", lambda s: search_node(s, notification_store=store))
        graph.add_node("list", lambda s: list_node(s, notification_store=store))
        graph.add_node("synthesize", lambda s: synthesize_node(s, llm=self.llm))

        graph.set_entry_point("parse_request")
        graph.add_conditional_edges(
            "parse_request",
            route_after_parse,
            {
                "send": "send",
                "acknowledge": "acknowledge",
                "search": "search",
                "list": "list",
                "parse_error": "parse_error",
            },
        )
        graph.add_edge("parse_error", END)
        graph.add_edge("store_error", END)
        for node in ("send", "acknowledge", "search", "list"):
            graph.add_conditional_edges(
                node, route_after_store_op, {"synthesize": "synthesize", "store_error": "store_error"}
            )
        graph.add_edge("synthesize", END)
        return graph.compile()

    def handle(self, request: str) -> SimpleNamespace:
        with _traced_invocation(
            self.langfuse_handler, "NotificationAgentGraph", ["notification"], {"request": request}
        ) as (config, set_answer):
            final_state = self.app.invoke({"request": request, "trace": []}, config=config)
            set_answer(final_state.get("answer"))
        return SimpleNamespace(**final_state)


if __name__ == "__main__":
    agent = NotificationAgentGraph()
    result = agent.handle("notify the chief compliance officer about the structuring pattern on case 1, it's urgent")
    print("\n".join(result.trace))
    print("\n--- ANSWER ---\n")
    print(result.answer)
