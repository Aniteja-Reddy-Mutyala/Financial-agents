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

from agent_common import STATUS_FAILED, STATUS_OK, STATUS_REJECTED, context_block
from agent_common import as_text, quote_in
from agent_common import default_llm as _default_llm
from agent_common import get_langfuse_handler as _get_langfuse_handler
from agent_common import log_step as _log
from agent_common import strip_count_claims as _strip_count_claims
from agent_common import traced_invocation as _traced_invocation
from bedrock_llm import BedrockSummarizer, BedrockUnavailable
from groq_llm import GroqSummarizer, GroqUnavailable
from openai_llm import OpenAISummarizer, OpenAIUnavailable
from anthropic_llm import AnthropicSummarizer, AnthropicUnavailable
from notification_prompts import (
    NOTIFICATION_SYNTHESIS_SYSTEM_PROMPT,
    PARSE_REQUEST_SYSTEM_PROMPT,
    build_parse_request_message,
    build_synthesis_message,
)
from case_store import DEFAULT_STORE_PATH as DEFAULT_CASE_STORE_PATH
from case_store import CaseStore, CaseStoreError
from record_query import (
    NOTIFICATION_NOUN,
    capped,
    count_answer,
    identifier_token,
    lookup_id,
    matches_identifier,
    named_ids,
    not_found_answer,
    recent_limit,
    sort_recent,
    truncation_notice,
    wants_count,
)
from notification_store import (
    RECIPIENT_DEFAULT_SEVERITY,
    VALID_SEVERITIES,
    VALID_STATUSES,
    NotificationStore,
    NotificationStoreError,
    normalize_recipient,
)

Chatter = Union[BedrockSummarizer, GroqSummarizer, OpenAISummarizer, AnthropicSummarizer]
ChatterUnavailable = (BedrockUnavailable, GroqUnavailable, OpenAIUnavailable, AnthropicUnavailable)
# A corrupted/unreadable data/notifications.json (OSError, bad JSON) or a
# malformed store request (NotificationStoreError) — degrade to a static
# answer, never crash .handle(). Same convention as case_agent.py.
StoreUnavailable = (OSError, json.JSONDecodeError, NotificationStoreError)

VALID_INTENTS = {"send", "acknowledge", "search", "list"}

# How many notifications a list/search reply shows. The store is asked for
# everything so the reply can say "showing N of M" instead of silently
# dropping the rest.
MAX_LISTED = 10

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

# Wording that decides severity in code, overriding the model (it labelled
# "FYI" items high). Only an unambiguous signal wins: low-only or high-only
# wording. Mixed or neutral wording ("priority", "important", "medium") keeps
# the model's parse. A negated high cue ("not urgent") counts as low.
_HIGH_WORDS = r"urgent(ly)?|critical(ly)?|asap|immediate(ly)?|emergency|severe|serious|right away|high"
_NEGATED_HIGH = re.compile(rf"\b(not|non|isn'?t|no)[- ]+({_HIGH_WORDS})\b", re.IGNORECASE)
_HIGH_CUES = re.compile(rf"\b({_HIGH_WORDS})\b", re.IGNORECASE)
_LOW_CUES = re.compile(r"\b(low|minor|routine|heads[- ]?up|fyi)\b", re.IGNORECASE)
# "case 3", "case #3", "case no. 3", "case id 3"
_CASE_REF = re.compile(r"\bcase\s*(?:#|no\.?|number|id)?\s*#?\s*(\d+)\b", re.IGNORECASE)


def _derive_severity(request: str) -> Optional[str]:
    """"low"/"high" when the request's wording unambiguously says so, else None."""
    negated = bool(_NEGATED_HIGH.search(request))
    low = bool(_LOW_CUES.search(request)) or negated
    high = bool(_HIGH_CUES.search(_NEGATED_HIGH.sub(" ", request)))
    if low and not high:
        return "low"
    if high and not low:
        return "high"
    return None


# Issue #39: the status filter is decided in code. A model mapped "not yet
# acknowledged" to status="acknowledged" (the opposite list). Negated or
# "still open" wording means unacknowledged ("sent"); a bare "acknowledged"
# means acknowledged. No cue at all keeps the model's parse.
_UNACKED_CUES = re.compile(
    r"\b(un-?acknowledged|unacked|"
    r"(?:not|never|isn'?t|aren'?t|wasn'?t|weren'?t|hasn'?t|haven'?t|hadn'?t)\s+(?:\w+\s+){0,2}?acknowledged|"
    r"yet\s+to\s+be\s+acknowledged|without\s+(?:an?\s+)?acknowledg\w*|"
    r"pending|outstanding|awaiting|unhandled|unresolved|still\s+need\w*)\b",
    re.IGNORECASE,
)
_ACKED_CUE = re.compile(r"\backnowledged\b", re.IGNORECASE)


def _derive_status(request: str) -> Optional[str]:
    """"sent" (unacknowledged) / "acknowledged" when the request's wording
    says so, else None (keep the model's parse)."""
    if _UNACKED_CUES.search(request):
        return "sent"
    if _ACKED_CUE.search(request):
        return "acknowledged"
    return None


_LEVEL_WORD = re.compile(r"\b(low|medium|high)\b", re.IGNORECASE)


def _derive_filter_severity(request: str) -> Optional[str]:
    """Severity a list/search request filters by (#49): a literal low/medium/high
    wins when exactly one is named; else unambiguous urgent/routine wording."""
    levels = {m.lower() for m in _LEVEL_WORD.findall(request)}
    if len(levels) == 1:
        return levels.pop()
    return None if levels else _derive_severity(request)


def _derive_case_id(request: str) -> Optional[int]:
    """The case number the request names, if it names exactly one."""
    ids = {int(m) for m in _CASE_REF.findall(request)}
    return ids.pop() if len(ids) == 1 else None


# #116: the store only knows three fictional roles, never a named person. A
# person the request names is accepted only as a typed field whose text really
# is in the request, and is never used as the recipient.
_ROLE_TERMS = re.compile(
    r"\b(cco|chief|compliance|officer|analyst|manager|team|department|desk)\b", re.IGNORECASE
)
_ROLE_NAMED = re.compile(
    r"\b(cco|chief compliance officer|compliance (analyst|manager)|analyst|manager)\b", re.IGNORECASE
)
_RESEND_CUE = re.compile(r"\b(again|re-?send|re-?sent|re-?notify)\b", re.IGNORECASE)
_BODY_SENTENCE = re.compile(r"[^.\n]*\bbody\b[^.\n]*(\.|$)", re.IGNORECASE)


def _named_person(value, request: str) -> str:
    """The person the model says the request names, only if that exact text is in the
    request and is not a role/team term; else ""."""
    name = as_text(value).strip()
    if not name or _ROLE_TERMS.search(name) or not quote_in(name, request):
        return ""
    return name


def _resend_of(request: str, context: str) -> Optional[int]:
    """The notification a resend means: the one number the earlier turn names, if the
    request says "again"/"resend". Never guessed from the model."""
    if not context or not _RESEND_CUE.search(request):
        return None
    ids = _notification_ids_in(context)
    return ids.pop() if len(ids) == 1 else None


def _unused_person_note(person: str, notification: dict) -> str:
    return (
        f"Note: I can only route to a Compliance Analyst, Compliance Manager or Chief Compliance Officer, "
        f"so '{person}' was not used; this was logged for the {notification['recipient']}."
    )


class NotificationState(TypedDict, total=False):
    request: str
    context: str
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


def _optional_int(value):
    """int(value), or None if it isn't int-coercible (an optional id)."""
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


_LOCAL_NOTE = "(Local demo notification log — nothing was delivered to a real person.)"


def _lookup_parse(request: str) -> Optional[dict]:
    """A plain "show notification 26" is read in code, with no model call (#59)."""
    notification_id = lookup_id(request, NOTIFICATION_NOUN)
    if notification_id is None:
        return None
    return {
        "intent": "search", "record_id": notification_id, "subject": "", "body": "", "query": "",
        "severity": None, "status": None, "recipient": None, "case_id": None,
    }


def _notification_ids_in(text: str) -> set:
    """Notification numbers a text names: "notification 3", "#3" (not "case #3")."""
    ids = set(named_ids(text or "", "notification"))
    ids |= {int(m) for m in re.findall(r"(?<!case )(?<!case)#\s*(\d+)", text or "", re.I)}
    return ids


def parse_request_node(state: NotificationState, *, llm: Chatter) -> dict:
    direct = _lookup_parse(state["request"])
    if direct:
        trace = _log(state, "NotificationOrchestrator", f"lookup of notification {direct['record_id']} read in code -> {direct}")
        return {"parsed": direct, "trace": trace}
    try:
        raw = llm.chat(PARSE_REQUEST_SYSTEM_PROMPT, build_parse_request_message(state["request"], state.get("context") or ""))
        parsed = json.loads(raw)
        intent = parsed.get("intent")
        if intent not in VALID_INTENTS:
            raise ValueError(f"malformed parse result: {parsed!r}")
        if intent == "send" and not as_text(parsed.get("subject")).strip():
            raise ValueError(f"'send' request had no subject: {parsed!r}")
        if intent == "acknowledge":
            try:
                parsed["notification_id"] = int(parsed.get("notification_id"))
            except (TypeError, ValueError):
                raise ValueError(f"'acknowledge' request named no notification id: {parsed!r}")
            if state.get("context") and parsed["notification_id"] not in _notification_ids_in(state["request"]) | _notification_ids_in(state["context"]):
                # #106: an id read from the earlier turn must be a notification number that turn really named.
                raise ValueError(f"notification id {parsed['notification_id']} is in neither the request nor the earlier conversation")
    except (BedrockUnavailable, GroqUnavailable, OpenAIUnavailable, AnthropicUnavailable, ValueError, json.JSONDecodeError, AttributeError) as exc:
        # Nothing structured to route on — covers both "the LLM call
        # itself failed" and "it returned something we can't act on."
        if not wants_count(state["request"]):
            parsed = {"intent": "unavailable", "error": str(exc)}
            trace = _log(state, "NotificationOrchestrator", f"parse failed ({exc})")
            return {"parsed": parsed, "trace": trace}
        # "How many notifications in total?" is answerable in code even when the parse failed (#59).
        parsed = {"intent": "list"}
        intent = "list"

    parsed["subject"] = as_text(parsed.get("subject")).strip()
    parsed["body"] = parsed.get("body") or ""
    parsed["query"] = as_text(parsed.get("query"))
    # None = "not specified". For "send", send_node picks the severity
    # (recipient's level, else medium) and a missing recipient means "route by severity"; for
    # "list"/"search" they're filters only if the request named one.
    parsed["severity"] = _clean(parsed.get("severity"), VALID_SEVERITIES)
    ignored_severity = None
    if parsed["severity"] and not SEVERITY_CUES.search(state["request"]):
        # Parsed severity isn't backed by anything the user said.
        ignored_severity, parsed["severity"] = parsed["severity"], None
    derived_note = None
    if intent == "send":
        # Code guarantee: unambiguous wording ("FYI", "urgent") decides severity.
        derived = _derive_severity(state["request"])
        if derived and derived != parsed["severity"]:
            derived_note = f"severity set to {derived!r} from the request wording (model said {parsed['severity']!r})"
            parsed["severity"] = derived
    parsed["status"] = _clean(parsed.get("status"), VALID_STATUSES)
    status_note = None
    if intent in ("list", "search"):
        # Code guarantee: the request's own wording decides the status filter.
        derived_status = _derive_status(state["request"])
        if derived_status and derived_status != parsed["status"]:
            status_note = f"status filter set to {derived_status!r} from the request wording (model said {parsed['status']!r})"
            parsed["status"] = derived_status
    if intent in ("list", "search"):
        # Code guarantee (#49): the severity filter comes from the request's own
        # wording, never from the model alone (parsed severity was already
        # dropped above if the request states none).
        derived_filter = _derive_filter_severity(state["request"])
        if derived_filter and derived_filter != parsed["severity"]:
            derived_note = f"severity filter set to {derived_filter!r} from the request wording (model said {parsed['severity']!r})"
            parsed["severity"] = derived_filter
    parsed["recipient"] = normalize_recipient(parsed.get("recipient"))
    person_note = None
    parsed["named_person"] = _named_person(parsed.get("named_person"), state["request"]) if intent == "send" else ""
    if parsed["named_person"] and parsed["recipient"] and not _ROLE_NAMED.search(state["request"]):
        # #116: a role guessed for a named person is not something the request states.
        person_note = f"dropped recipient {parsed['recipient']!r}: the request names {parsed['named_person']!r}, not that role"
        parsed["recipient"] = None
    if intent == "send":
        parsed["resend_of"] = _resend_of(state["request"], state.get("context") or "")
    parsed["case_id"] = _optional_int(parsed.get("case_id"))
    case_note = None
    in_text = {int(n) for n in re.findall(r"\d+", state["request"])}
    if parsed["case_id"] in in_text and parsed["case_id"] not in named_ids(state["request"], r"case"):
        # A number that only appears inside something else (an account name like
        # TEST-ACCT-9998) is not case 9998 (#59).
        case_note = f"ignored case id {parsed['case_id']}: the request has that number, but not as a case"
        parsed["case_id"] = None
    if intent == "send":
        # A "case N" in the request wins over a missing or different model id.
        named_case = _derive_case_id(state["request"])
        if named_case is not None:
            parsed["case_id"] = named_case
    list_notes = []
    if intent in ("list", "search"):
        if wants_count(state["request"]):
            parsed["count_only"] = True
        limit = recent_limit(state["request"])
        if limit:
            parsed["limit"] = limit
        token = identifier_token(state["request"])
        if token:
            list_notes.append(f"identifier {token!r} named in the request; searching for it")
            parsed["intent"] = intent = "search"
            if token.lower() not in parsed["query"].lower():
                parsed["query"] = token
    trace = _log(state, "NotificationOrchestrator", f"parsed -> {parsed}")
    if ignored_severity:
        trace = _log({"trace": trace}, "NotificationOrchestrator", f"ignored unstated severity {ignored_severity!r}")
    if derived_note:
        trace = _log({"trace": trace}, "NotificationOrchestrator", derived_note)
    if status_note:
        trace = _log({"trace": trace}, "NotificationOrchestrator", status_note)
    for note in [case_note, person_note, *list_notes]:
        if note:
            trace = _log({"trace": trace}, "NotificationOrchestrator", note)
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
    return {"answer": answer, "status": STATUS_FAILED, "trace": trace}


def store_error_node(state: NotificationState) -> dict:
    error = state["result"].get("error", "unknown")
    answer = (
        "I couldn't reach the local notification log, so I can't send or look up notifications right now "
        f"(reason: {error}). Please try again in a moment."
    )
    trace = _log(state, "NotificationSummarizer", "notification store error — static fallback answer")
    return {"answer": answer, "status": STATUS_FAILED, "trace": trace}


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
    # A case_id the Case store positively says doesn't exist blocks the send
    # (nothing is created). A missing/unreadable Case store is "no check" and
    # still sends — see _case_warning.
    warning = _case_warning(p["case_id"], case_store)
    if warning:
        trace = _log(state, "NotificationSummarizer", f"send blocked: {warning}")
        return {"result": {"send_blocked": warning}, "trace": trace}
    # Severity: an explicit one wins; else the named recipient's own level;
    # "medium" only when neither was given.
    subject, body, case_id = p["subject"], p["body"], p["case_id"]
    original = None
    if p.get("resend_of") is not None:
        # #116: a resend keeps the original's subject, body, case and (unless restated) severity.
        try:
            original = notification_store.get_notification(p["resend_of"])
        except NotificationStoreError:
            original = None
        except (OSError, json.JSONDecodeError) as exc:
            trace = _log(state, "NotificationSummarizer", f"notification store unavailable ({exc})")
            return {"result": {"error": str(exc)}, "trace": trace}
    if original:
        subject, body = original["subject"], original["body"]
        if case_id is None:
            case_id = original["case_id"]
    severity = p["severity"] or (original or {}).get("severity") or RECIPIENT_DEFAULT_SEVERITY.get(p["recipient"], "medium")
    try:
        notification = notification_store.create_notification(
            subject, body, severity, recipient=p["recipient"], case_id=case_id
        )
    except StoreUnavailable as exc:
        trace = _log(state, "NotificationSummarizer", f"notification store unavailable ({exc})")
        return {"result": {"error": str(exc)}, "trace": trace}
    trace = _log(state, "NotificationSummarizer", f"sent notification: {notification}")
    result = {"sent_notification": notification}
    if original:
        result["resent_from"] = original["id"]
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


def _shape(notifications: list, p: dict) -> dict:
    """Newest first, then the cap and the true total of the filtered list (#49, #59)."""
    notifications = sort_recent(notifications, "created")
    out = capped("notifications", notifications, MAX_LISTED, p.get("limit"))
    if p.get("count_only"):
        out["count_only"] = True
        out["breakdown"] = {s: sum(1 for n in notifications if n["status"] == s) for s in sorted(VALID_STATUSES)}
    return out


def _truncation_notice(result: dict) -> str:
    return truncation_notice(result, "notifications", "notifications", "narrow by status, recipient or a search term")


def search_node(state: NotificationState, *, notification_store: NotificationStore) -> dict:
    p = state["parsed"]
    token = None
    try:
        if p.get("record_id") is not None:
            try:
                found = [notification_store.get_notification(p["record_id"])]
            except NotificationStoreError:
                found = []
            result = {"notifications": found, "total": len(found), "query": f"notification {p['record_id']}"}
            if not found:
                result["not_found"] = f"notification #{p['record_id']}"
            outcome = "found" if found else "not found"
            trace = _log(state, "NotificationRetriever", f"lookup of notification {p['record_id']}: {outcome}")
            return {"result": result, "trace": trace}
        if not p["query"].strip() and p["severity"]:
            # "search the low severity notifications": no term, only a filter.
            notifications = notification_store.list_notifications(
                status=p["status"], recipient=p["recipient"], limit=None, severity=p["severity"]
            )
        else:
            notifications = notification_store.search_notifications(
                p["query"], status=p["status"], recipient=p["recipient"], limit=None, severity=p["severity"]
            )
        token = identifier_token(state["request"])
        if token:
            notifications = [n for n in notifications if matches_identifier(token, n["subject"], n["body"])]
    except StoreUnavailable as exc:
        trace = _log(state, "NotificationRetriever", f"notification store unavailable ({exc})")
        return {"result": {"error": str(exc)}, "trace": trace}
    result = {"query": p["query"], "status": p["status"], "recipient": p["recipient"], "severity": p["severity"], **_shape(notifications, p)}
    if token and not result["notifications"]:
        result["not_found"] = f"a notification matching '{token}'"
    trace = _log(state, "NotificationRetriever", f"found {result['total']} notification(s) matching {p['query']!r}")
    return {"result": result, "trace": trace}


def list_node(state: NotificationState, *, notification_store: NotificationStore) -> dict:
    p = state["parsed"]
    try:
        notifications = notification_store.list_notifications(
            status=p["status"], recipient=p["recipient"], limit=None, severity=p["severity"]
        )
    except StoreUnavailable as exc:
        trace = _log(state, "NotificationRetriever", f"notification store unavailable ({exc})")
        return {"result": {"error": str(exc)}, "trace": trace}
    result = {"status": p["status"], "recipient": p["recipient"], "severity": p["severity"], **_shape(notifications, p)}
    trace = _log(state, "NotificationRetriever", f"found {result['total']} notification(s)")
    return {"result": result, "trace": trace}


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
    elif "send_blocked" in result:
        lines.append(_send_blocked_answer(result["send_blocked"]))
    elif "acknowledged_notification" in result:
        n = result["acknowledged_notification"]
        lines.append(f"Notification #{n['id']} ('{n['subject']}') is acknowledged by {n['recipient']}.")
    elif "rejected" in result:
        lines.append(f"Couldn't acknowledge that notification: {result['rejected']}.")
    elif "notifications" in result:
        scope = ""
        if result.get("status"):
            scope += f" with status '{result['status']}'"
        if result.get("severity"):
            scope += f" with severity '{result['severity']}'"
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
            if _truncation_notice(result):
                lines.append(_truncation_notice(result))
    else:
        lines.append("Nothing to report.")
    lines.append("(Local demo notification log — nothing was delivered to a real person.)")
    return "\n".join(lines)


def _send_blocked_answer(warning: str) -> str:
    return (
        f"I didn't send that notification: {warning}. Check the case id (or open the case first) "
        "and try again. (Local demo notification log — nothing was sent.)"
    )


# A reply claiming a real delivery channel was used. Nothing here is ever
# emailed/texted/paged — the notification is only logged (#34).
_FALSE_DELIVERY = re.compile(
    r"[^.\n]*\b(e-?mail(ed)?|text(ed)?|sms|paged?|pager|slack|messaged)\b[^.\n]*(\.|$)", re.IGNORECASE
)


def _guard_delivery_claims(answer: str, result: dict) -> str:
    """Code guarantee: only for a "sent" result, any sentence claiming an
    email/text/page/SMS went out is replaced by a plain "logged" statement."""
    n = result.get("sent_notification")
    if not n or not _FALSE_DELIVERY.search(answer):
        return answer
    logged = f"Notification #{n['id']} logged for {n['recipient']} (local log only; nothing was emailed or texted)."
    return _FALSE_DELIVERY.sub(" " + logged, answer, count=1) if not _FALSE_DELIVERY.sub("", answer, count=1).strip() else (
        _FALSE_DELIVERY.sub("", answer).strip() + "\n" + logged
    )


# "Notification #N" / "logged: #N" -- the id the model attached to the new record (#63).
_NOTIFICATION_ID_REF = re.compile(r"\b((?:notification\s+(?:logged\s*:?\s*)?|logged\s*:?\s*))#(\d+)", re.IGNORECASE)


def _fix_sent_id(answer: str, result: dict) -> str:
    """Code guarantee: for a "sent" result, the id a reply attaches to the new
    notification is always the stored one (a model once wrote #3 for id 31)."""
    n = result.get("sent_notification")
    if not n:
        return answer
    return _NOTIFICATION_ID_REF.sub(lambda m: f"{m.group(1)}#{n['id']}", answer)


def _guard_send_claims(answer: str, state: NotificationState) -> str:
    """Code guarantees for a "sent" answer (#116): no sentence about a body that
    was never given, and a fixed note when the named person could not be used."""
    n = state["result"].get("sent_notification")
    if not n:
        return answer
    person = state["parsed"].get("named_person")
    if not (n.get("body") or "").strip():
        answer = _BODY_SENTENCE.sub("", answer).strip()
    if person:
        # A sentence naming the person would claim they got it.
        answer = re.sub(rf"[^.\n]*{re.escape(person)}[^.\n]*(\.|$)", "", answer, flags=re.IGNORECASE).strip()
    if not answer:
        answer = f"Notification #{n['id']} ('{n['subject']}', {n['severity']} severity) logged for {n['recipient']}."
    person = state["parsed"].get("named_person")
    if person:
        answer = f"{answer}\n{_unused_person_note(person, n)}"
    return answer


def _fixed_answer(result: dict, parsed: dict) -> Optional[str]:
    """Answers decided in code, no model call: a record that isn't there, and counts (#52, #59)."""
    if result.get("not_found"):
        return not_found_answer(result["not_found"], _LOCAL_NOTE)
    if result.get("count_only"):
        parts = []
        if result.get("status"):
            parts.append(f"with status '{result['status']}'")
        if result.get("severity"):
            parts.append(f"with severity '{result['severity']}'")
        if result.get("recipient"):
            parts.append(f"to {result['recipient']}")
        scope = (" " + " ".join(parts)) if parts else " in total"
        breakdown = None if result.get("status") else result.get("breakdown")
        return f"{count_answer('notifications', result['total'], scope, breakdown)} {_LOCAL_NOTE}"
    return None


def synthesize_node(state: NotificationState, *, llm: Chatter) -> dict:
    fixed = _fixed_answer(state["result"], state["parsed"])
    if fixed:
        trace = _log(state, "NotificationSummarizer", "answer decided in code (no LLM call)")
        return {"answer": fixed, "trace": trace}
    if "send_blocked" in state["result"]:
        # Fixed wording, no LLM call: a model must never be able to say "sent" here.
        trace = _log(state, "NotificationSummarizer", "send blocked; fixed answer (no LLM call)")
        return {"answer": _send_blocked_answer(state["result"]["send_blocked"]), "status": STATUS_REJECTED, "trace": trace}
    try:
        answer = llm.chat(
            NOTIFICATION_SYNTHESIS_SYSTEM_PROMPT, build_synthesis_message(state["parsed"], state["result"])
        )
        trace = _log(state, "NotificationSummarizer", f"generated via {llm.model_id}")
        answer = _strip_count_claims(_fix_sent_id(_guard_delivery_claims(answer, state["result"]), state["result"]))
        answer = _guard_send_claims(answer, state)
        notice = _truncation_notice(state["result"])
        if notice:
            # Code guarantee: a cut list is never presented as the whole list.
            answer = f"{answer}\n{notice}"
    except ChatterUnavailable as exc:
        answer = _template_draft(state)
        if state["result"].get("sent_notification") and state["parsed"].get("named_person"):
            answer = _guard_send_claims(answer.replace(_LOCAL_NOTE, "").rstrip(), state) + "\n" + _LOCAL_NOTE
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

    def handle(self, request: str, context: str = "") -> SimpleNamespace:
        """`context` is the earlier chat turn as plain text (#106), used only to
        resolve which notification "acknowledge it" means; nothing is stored."""
        with _traced_invocation(
            self.langfuse_handler, "NotificationAgentGraph", ["notification"], {"request": request}
        ) as (config, set_answer):
            final_state = self.app.invoke({"request": request, "context": context or "", "trace": []}, config=config)
            set_answer(final_state.get("answer"))
        return SimpleNamespace(**{"status": STATUS_OK, **final_state})


if __name__ == "__main__":
    agent = NotificationAgentGraph()
    result = agent.handle("notify the chief compliance officer about the structuring pattern on case 1, it's urgent")
    print("\n".join(result.trace))
    print("\n--- ANSWER ---\n")
    print(result.answer)
