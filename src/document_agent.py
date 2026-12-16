"""Document Review agent — a fully independent domain agent alongside the
others (see notification_agent.py, which this mirrors). Scope: a
**local-simulation** FDA/HIPAA record / access-log review sign-off tracker
(src/document_store.py — JSON-file-backed, no real document system) with a
**submit/sign_off/search/list** capability. A submitted document is routed
to a *simulated* reviewer role by doc type unless the request names one.

Graph shape:

    parse_request --[submit]---> submit ---[ok]--> synthesize --> END
    parse_request --[sign_off]-> sign_off -[ok]--> synthesize --> END
    parse_request --[search]---> search ---[ok]--> synthesize --> END
    parse_request --[list]-----> list -----[ok]--> synthesize --> END
    parse_request --[parse failed / unknown intent]--> parse_error --> END
    (any store-touching node, on a corrupted/unreadable store) --[store error]--> store_error --> END

A sign_off naming an unknown or already-reviewed document id is NOT a
store error — it's a normal "rejected" outcome that still goes through
synthesize (same asymmetry as notification_agent.acknowledge_node).
"""
import json
import re
from pathlib import Path
from types import SimpleNamespace
from typing import List, Optional, TypedDict, Union

from langgraph.graph import END, StateGraph

from agent_common import STATUS_FAILED, STATUS_OK, STATUS_REJECTED
from claim_guards import document_answer_matches_result, rejected_signoff_answer, strip_unsupported_promises
from agent_common import as_text
from agent_common import default_llm as _default_llm
from agent_common import strip_count_claims
from agent_common import get_langfuse_handler as _get_langfuse_handler
from agent_common import log_step as _log
from agent_common import traced_invocation as _traced_invocation
from case_store import DEFAULT_STORE_PATH as DEFAULT_CASE_STORE_PATH
from case_store import CaseStore, CaseStoreError
from bedrock_llm import BedrockSummarizer, BedrockUnavailable
from document_prompts import (
    DOCUMENT_SYNTHESIS_SYSTEM_PROMPT,
    PARSE_REQUEST_SYSTEM_PROMPT,
    build_parse_request_message,
    build_synthesis_message,
)
from document_store import (
    VALID_DECISIONS,
    VALID_DOC_TYPES,
    VALID_STATUSES,
    DocumentStore,
    DocumentStoreError,
    normalize_reviewer,
)
from groq_llm import GroqSummarizer, GroqUnavailable
from openai_llm import OpenAISummarizer, OpenAIUnavailable
from anthropic_llm import AnthropicSummarizer, AnthropicUnavailable
from record_query import (
    DOCUMENT_NOUN,
    named_ids,
    capped,
    count_answer,
    identifier_token,
    lookup_id,
    matches_identifier,
    not_found_answer,
    recent_limit,
    sort_recent,
    truncation_notice,
    wants_count,
)

Chatter = Union[BedrockSummarizer, GroqSummarizer, OpenAISummarizer, AnthropicSummarizer]
ChatterUnavailable = (BedrockUnavailable, GroqUnavailable, OpenAIUnavailable, AnthropicUnavailable)
# A corrupted/unreadable data/documents.json (OSError, bad JSON) or a
# malformed store request (DocumentStoreError) — degrade to a static
# answer, never crash .handle().
StoreUnavailable = (OSError, json.JSONDecodeError, DocumentStoreError)

VALID_INTENTS = {"submit", "sign_off", "search", "list"}

# How many documents a list/search reply shows; the true total is always stated when cut.
MAX_LISTED = 10


class DocumentState(TypedDict, total=False):
    request: str
    original_query: str
    read_only: bool
    parsed: dict
    result: dict
    answer: str
    status: str
    trace: List[str]


def _clean(value, valid: set):
    return value if value in valid else None


def _optional_int(value):
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


# Words that, on their own, are a placeholder rather than a real document
# name — the LLM sometimes invents "Document for Review" when none was given.
_PLACEHOLDER_WORDS = {
    "a", "an", "the", "for", "of", "to", "document", "documents", "record", "records",
    "review", "reviews", "submission", "untitled", "new", "item", "file", "doc",
}


def _is_placeholder_title(title) -> bool:
    words = re.findall(r"[a-z0-9]+", str(title or "").lower())
    return not words or all(w in _PLACEHOLDER_WORDS for w in words)


# Issue #26: a status lookup ("Is the Q3 audit trail sign-off done?") is often
# mis-parsed as sign_off with no id, or as "none". Those degrade to a
# read-only search instead of a parse error, but only when the request has a
# review-status cue (so gibberish/greetings still get the rephrase answer).
_STATUS_CUE = re.compile(r"\b(review\w*|sign(?:ed)?[- ]?off|approv\w*|reject\w*|pending|status)\b", re.I)
_FUZZY_STOPWORDS = {
    "the", "and", "for", "has", "was", "did", "does", "had", "yet", "still", "been", "any", "who",
    "what", "where", "when", "which", "that", "this", "with", "from", "have", "can", "you", "tell",
    "show", "check", "look", "lookup", "update", "stand", "stands", "done", "mine", "else", "not",
    "are", "its", "our", "his", "her", "them", "they", "someone", "anyone", "about", "outcome",
    "review", "reviews", "reviewed", "reviewing", "reviewer", "status", "sign", "signed", "off",
    "approve", "approved", "approval", "approving", "reject", "rejected", "pending", "waiting",
    "completed", "complete", "document", "documents", "record", "records", "log", "logs", "doc",
    "happened", "right", "now", "please", "whether", "if", "or", "is", "of", "to", "on", "in", "my", "it",
}


def _fuzzy_tokens(text) -> set:
    return {w for w in re.findall(r"[a-z0-9]+", str(text or "").lower()) if w not in _FUZZY_STOPWORDS and len(w) > 1}


def _id_in_text(doc_id: int, text: str) -> bool:
    return any(int(n) == doc_id for n in re.findall(r"\d+", text or ""))


# #30: "review 1" / "document #1" / a bare "1" is an id lookup, not a text search.
_ID_REF = re.compile(r"^\s*(?:(?:review|document|doc)\s*(?:#|no\.?|number|id)?\s*)?#?\s*(\d+)\s*[?.!]*\s*$", re.I)
_ID_REF_IN_TEXT = re.compile(r"\b(?:review|document|doc)\s*(?:#|no\.?|number|id)?\s*#?\s*(\d+)\b", re.I)


def _referenced_id(query, fuzzy_text=None) -> Optional[int]:
    m = _ID_REF.match(query or "")
    if m:
        return int(m.group(1))
    m = _ID_REF_IN_TEXT.search(query or "") or _ID_REF_IN_TEXT.search(fuzzy_text or "")
    return int(m.group(1)) if m else None


# #54: a status question ("Is it approved yet?") must never mutate the store,
# even when the LLM parses it as sign_off/approved (measured ~10% of live runs,
# and the Orchestrator may hand over the planner's rewrite, not the user's words).
# A sign_off needs an explicit decision cue in the request text itself, and a
# question-shaped request only counts when it is a polite imperative.
_DECISION_CUE = re.compile(
    r"\b(?:approve|reject|deny)\b"
    r"|\bsign(?:ing)?\s+(?:\w+\s+){0,2}off\b"
    r"|\bmark\b[^.?!]{0,60}?\b(?:as\s+)?(?:approved|rejected)\b"
    r"|\bas\s+(?:approved|rejected)\b",
    re.I,
)
_QUESTION_SHAPED = re.compile(
    r"\?\s*$|^\s*(?:is|are|was|were|has|have|had|did|does|do|what|what's|whats|where|who|when|how|any)\b"
    r"|\bstatus\s+of\b|\b(?:should|shall)\s+(?:i|we)\b",
    re.I,
)
_POLITE_REQUEST = re.compile(
    r"\b(?:(?:can|could|would|will)\s+you(?:\s+please)?|please)\s+"
    r"(?:go\s+ahead\s+and\s+)?(?:approve|reject|deny|sign|mark)\b",
    re.I,
)


def _own_request_text(request) -> str:
    """The request itself, without context the Orchestrator appends after it."""
    text = str(request or "").split("\n", 1)[0]
    return text.split(' ("it" refers', 1)[0].split(" (regarding case", 1)[0]


_BOUNDARY = re.compile(r"[,;.?!]")
_DECISION_MAP = {"approve": "approved", "reject": "rejected"}


def _validated_decision(parsed: dict, request, original_query=None) -> Optional[str]:
    """The decision the user really ordered, or None (-> read-only). The parse LLM
    must name it (`decision_requested`) AND quote the user's own words
    (`decision_evidence`); code accepts it only if that quote is really in what the
    user typed (`original_query` when the Orchestrator rewrote it), contains a
    decision word, and is not the tail of a question ("should I approve ...")."""
    try:
        decision = _DECISION_MAP.get(str(parsed.get("decision_requested")).strip().lower())
        evidence = " ".join(str(parsed.get("decision_evidence") or "").split())
        if not decision or not evidence or not _DECISION_CUE.search(evidence):
            return None
        text = " ".join(_own_request_text(original_query or request).split())
        at = text.lower().find(evidence.lower())
        if at < 0:
            return None
        # The clause up to and including the quote: "should I approve review 1" is a question.
        head = _BOUNDARY.split(text[: at + len(evidence)])[-1]
        if _QUESTION_SHAPED.search(head) and not _POLITE_REQUEST.search(head):
            return None
        return decision
    except (AttributeError, TypeError):
        return None


def _validated_status_question(parsed: dict, request, original_query=None) -> bool:
    """True when the user also asked for the document's status in the same message (#123).
    The parse LLM must quote that question (`status_question_evidence`) and code accepts it
    only if the quote is really in what the user typed and carries a status cue. Only used
    next to an already validated sign-off; it never causes a write. Never raises."""
    try:
        evidence = " ".join(str(parsed.get("status_question_evidence") or "").split())
        if not evidence or not (_STATUS_CUE.search(evidence) or re.search(r"\bstands?\b", evidence, re.I)):
            return False
        return evidence.lower() in " ".join(_own_request_text(original_query or request).split()).lower()
    except (AttributeError, TypeError):
        return False


# #52: a status question that only points at a document ("Is it approved yet?",
# "whats the status of that one?") names nothing to search for. It resolves in
# code to the pending / most recent document and is answered read-only.
_REFERENT = re.compile(
    r"\b(?:it|its|that(?:\s+one)?|this(?:\s+one)?|them|those|these|(?:the|that|this)\s+(?:document|doc|record|log|review|one))\b",
    re.I,
)
_REFERENT_FILLER = {
    "whats", "one", "yet", "anyone", "anybody", "somebody", "been", "got", "ones", "get", "gotten",
    "approval", "approved", "rejected", "decision", "decided", "go", "went", "finished", "done",
}


_STATUS_ASK = re.compile(r"\bwhether\b|^\W*(?:check|see|find\s+out|tell\s+me|let\s+me\s+know|look\s+up)\b", re.I)


def _is_status_question(text: str) -> bool:
    text = _own_request_text(text)
    return bool(_QUESTION_SHAPED.search(text) or _STATUS_ASK.search(text)) and not _POLITE_REQUEST.search(text) and bool(_STATUS_CUE.search(text))


def _is_bare_referential_question(request) -> bool:
    """A status question with a referent ("it", "that one") and nothing else to match on."""
    text = _own_request_text(request)
    if not _is_status_question(text) or not _REFERENT.search(text) or re.search(r"\d", text) or identifier_token(text):
        return False
    rest = _REFERENT.sub(" ", text)
    return not (_fuzzy_tokens(rest) - _REFERENT_FILLER)


def _referent_context(request) -> str:
    """What the Orchestrator said "it" refers to (the part after the request itself)."""
    text = str(request or "")
    if ' ("it" refers' in text:
        return text.split(' ("it" refers', 1)[1]
    return text.split("\n", 1)[1] if "\n" in text else ""


def _resolve_referent(request, documents: list) -> Optional[dict]:
    """The document a bare referential question is about: the one the context names
    (best word overlap with its title), else the most recent pending one, else the
    most recent document. None only when there are no documents."""
    if not documents:
        return None
    recent = sorted(documents, key=lambda d: (d["created"], d["id"]), reverse=True)
    context = _fuzzy_tokens(_referent_context(request))
    if context:
        scored = [(len(context & _fuzzy_tokens(d["title"])), d) for d in recent]
        best = max(n for n, _ in scored)
        if best > 0:
            return next(d for n, d in scored if n == best)
    return next((d for d in recent if d["status"] == "pending"), recent[0])


_DOC_WORD = re.compile(r"\b(?:documents?|docs?|records?|logs?|reviews?)\b", re.IGNORECASE)
_LOCAL_NOTE = "(Local demo document review log — nothing was sent to a real reviewer.)"


def _lookup_parse(request: str) -> Optional[dict]:
    """A plain "show me document 9" is read in code, with no model call (#59)."""
    document_id = lookup_id(request, DOCUMENT_NOUN)
    if document_id is None:
        return None
    return {
        "intent": "search", "record_id": document_id, "title": "", "notes": "", "query": "",
        "doc_type": None, "status": None, "reviewer": None, "case_id": None,
    }


def _search_fallback(state: DocumentState, why: str) -> dict:
    """Read-only status-lookup search: no filters, no writes."""
    request = state["request"]
    parsed = {
        "intent": "search", "title": "", "notes": "", "query": "", "doc_type": None, "status": None,
        "reviewer": None, "case_id": None, "fuzzy_text": request,
    }
    token = identifier_token(request)
    if token:
        parsed["identifier"] = token
    trace = _log(state, "DocumentOrchestrator", f"parse degraded to read-only search ({why})")
    return {"parsed": parsed, "trace": trace}


def _referential_parse(state: DocumentState) -> dict:
    """Decided in code and never a write: a question cannot sign off (#54, #52)."""
    parsed = {
        "intent": "search", "title": "", "notes": "", "query": "", "doc_type": None, "status": None,
        "reviewer": None, "case_id": None, "referential": True,
    }
    trace = _log(state, "DocumentOrchestrator", "status question about a referenced document; resolving it in code (read-only)")
    return {"parsed": parsed, "trace": trace}


def parse_request_node(state: DocumentState, *, llm: Chatter) -> dict:
    direct = _lookup_parse(state["request"])
    if direct:
        trace = _log(state, "DocumentOrchestrator", f"lookup of document {direct['record_id']} read in code -> {direct}")
        return {"parsed": direct, "trace": trace}
    try:
        raw = llm.chat(PARSE_REQUEST_SYSTEM_PROMPT, build_parse_request_message(state["request"], state.get("original_query") or ""))
        parsed = json.loads(raw)
        intent = parsed.get("intent")
        if intent == "none" and wants_count(state["request"]):
            # "How many documents are pending?" is a count, not a status lookup (#59).
            parsed["intent"] = intent = "list"
        if intent == "none" and identifier_token(state["request"]) and _DOC_WORD.search(state["request"]):
            # "show me document NONEXISTENT-ZZZ": a named document is a lookup, so answer found / not found (#52).
            parsed["intent"] = intent = "search"
        if (
            intent in ("sign_off", "none", "search", "list")
            and _is_bare_referential_question(state["request"])
            and _referenced_id(parsed.get("query")) is None
            # A validated order next to the status question ("status of that doc? and approve it")
            # is not a bare question: it goes on to the sign-off path (#123).
            and not (intent == "sign_off" and _validated_decision(parsed, state["request"], state.get("original_query")))
        ):
            return _referential_parse(state)
        if state.get("read_only") and intent in ("submit", "sign_off"):
            # Set by the Orchestrator when the planner's status-lookup guard
            # routed here: a status-framed query must never write.
            return _search_fallback(state, f"read-only request parsed as {intent}")
        if intent == "sign_off":
            decision = _validated_decision(parsed, state["request"], state.get("original_query"))
            if decision is None:
                if _STATUS_CUE.search(state["request"] or "") or _STATUS_CUE.search(state.get("original_query") or ""):
                    # A status question, or the user's own words ordered no decision
                    # (the dispatched text is a planner rewrite): answer read-only.
                    return _search_fallback(state, "sign_off without an explicit decision in the request (status question)")
                raise ValueError(f"'sign_off' request had no explicit approve/reject decision: {parsed!r}")
            parsed["decision"] = decision
            parsed["also_status"] = _validated_status_question(parsed, state["request"], state.get("original_query"))
        # An explicit sign-off that names no id at all ("please sign off the Q3 log as
        # approved") is resolved in sign_off_node against the single matching pending
        # document, or refused; never guessed from the LLM's parse.
        no_id_sign_off = (
            intent == "sign_off"
            and parsed.get("decision") in VALID_DECISIONS
            and not re.search(r"\b\d+\b", _own_request_text(state["request"]))  # "Q3" is not an id
        )
        if _STATUS_CUE.search(state["request"] or ""):
            if intent == "none":
                return _search_fallback(state, "intent none on a status-style request")
            if intent == "sign_off" and not no_id_sign_off:
                doc_id = _optional_int(parsed.get("document_id"))
                if doc_id is None or parsed.get("decision") not in VALID_DECISIONS:
                    return _search_fallback(state, "sign_off without usable id/decision")
                if not _id_in_text(doc_id, state["request"]):
                    return _search_fallback(state, f"sign_off id {doc_id} not in request text")
        if intent not in VALID_INTENTS:
            raise ValueError(f"malformed parse result: {parsed!r}")
        if intent == "submit" and _is_placeholder_title(parsed.get("title")):
            raise ValueError(f"'submit' request had no title: {parsed!r}")
        if intent == "sign_off" and no_id_sign_off:
            parsed["document_id"] = None
        elif intent == "sign_off":
            try:
                parsed["document_id"] = int(parsed.get("document_id"))
            except (TypeError, ValueError):
                raise ValueError(f"'sign_off' request named no document id: {parsed!r}")
            if parsed.get("decision") not in VALID_DECISIONS:
                raise ValueError(f"'sign_off' request had no approve/reject decision: {parsed!r}")
            if not _id_in_text(parsed["document_id"], state["request"]):
                raise ValueError(f"'sign_off' id not present in request text: {parsed!r}")
    except (BedrockUnavailable, GroqUnavailable, OpenAIUnavailable, AnthropicUnavailable, ValueError, json.JSONDecodeError, AttributeError) as exc:
        if _is_bare_referential_question(state["request"]):
            return _referential_parse(state)
        if not wants_count(state["request"]):
            parsed = {"intent": "unavailable", "error": str(exc)}
            trace = _log(state, "DocumentOrchestrator", f"parse failed ({exc})")
            return {"parsed": parsed, "trace": trace}
        # "How many documents in total?" is answerable in code even when the parse failed (#59).
        parsed = {"intent": "list"}
        intent = "list"

    parsed["title"] = as_text(parsed.get("title")).strip()
    parsed["notes"] = parsed.get("notes") or ""
    parsed["query"] = as_text(parsed.get("query"))
    parsed["doc_type"] = _clean(parsed.get("doc_type"), VALID_DOC_TYPES)
    parsed["status"] = _clean(parsed.get("status"), VALID_STATUSES)
    parsed["reviewer"] = normalize_reviewer(parsed.get("reviewer"))
    parsed["case_id"] = _optional_int(parsed.get("case_id"))
    notes = []
    in_text = {int(n) for n in re.findall(r"\d+", state["request"])}
    if parsed["case_id"] in in_text and parsed["case_id"] not in named_ids(state["request"], r"case"):
        # A number that only appears inside something else (an account name) is not a case id (#59).
        notes.append(f"ignored case id {parsed['case_id']}: the request has that number, but not as a case")
        parsed["case_id"] = None
    if parsed.get("intent", intent) in ("list", "search"):
        if wants_count(state["request"]):
            parsed["count_only"] = True
        limit = recent_limit(state["request"])
        if limit:
            parsed["limit"] = limit
        token = identifier_token(state["request"])
        if token:
            # A named document ("NONEXISTENT-ZZZ") must really match; never list unrelated records (#52).
            parsed["identifier"] = token
            if parsed["intent"] == "list":
                parsed["intent"] = "search"
            if token.lower() not in parsed["query"].lower():
                parsed["query"] = token
            notes.append(f"identifier {token!r} named in the request; only matching documents are shown")
    trace = _log(state, "DocumentOrchestrator", f"parsed -> {parsed}")
    for note in notes:
        trace = _log({"trace": trace}, "DocumentOrchestrator", note)
    return {"parsed": parsed, "trace": trace}


def route_after_parse(state: DocumentState) -> str:
    intent = state["parsed"].get("intent")
    return intent if intent in VALID_INTENTS else "parse_error"


def parse_error_node(state: DocumentState) -> dict:
    error = state["parsed"].get("error", "unknown")
    if "had no title" in error:
        answer = (
            "I didn't submit anything: I need a title for the document. "
            "What record or access log should I submit for review (for example, \"Q3 HIPAA access log\")?"
        )
    else:
        answer = (
        "I couldn't understand that document review request well enough to act on it. "
        "Could you rephrase it — what record or access log to submit for review, or a "
        "document number to approve or reject? You can also ask me to search or list documents."
        )
    trace = _log(state, "DocumentSummarizer", f"parse error ({error}) — static fallback answer")
    return {"answer": answer, "status": STATUS_FAILED, "trace": trace}


def store_error_node(state: DocumentState) -> dict:
    error = state["result"].get("error", "unknown")
    answer = (
        "I couldn't reach the local document review log, so I can't submit or look up documents right now "
        f"(reason: {error}). Please try again in a moment."
    )
    trace = _log(state, "DocumentSummarizer", "document store error — static fallback answer")
    return {"answer": answer, "status": STATUS_FAILED, "trace": trace}


def route_after_store_op(state: DocumentState) -> str:
    return "store_error" if "error" in state["result"] else "synthesize"


def _case_warning(case_id, case_store: Optional[CaseStore]) -> Optional[str]:
    """Best-effort check that `case_id` exists in the Case store: a warning
    string if it definitely doesn't, else None. Never raises and never
    creates data/cases.json — with no injected store, the default one is
    used only if its file already exists. Any store trouble means "no
    check", not a failed submission."""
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


def submit_node(state: DocumentState, *, document_store: DocumentStore, case_store: Optional[CaseStore] = None) -> dict:
    p = state["parsed"]
    # A case_id the Case store positively says doesn't exist blocks the submit
    # (no record is created). A missing/unreadable Case store is "no check" and
    # still submits — see _case_warning.
    warning = _case_warning(p["case_id"], case_store)
    if warning:
        trace = _log(state, "DocumentSummarizer", f"submit blocked: {warning}")
        return {"result": {"submit_blocked": warning}, "trace": trace}
    try:
        document = document_store.submit_document(
            p["title"], p["doc_type"] or "other", reviewer=p["reviewer"], notes=p["notes"], case_id=p["case_id"]
        )
    except StoreUnavailable as exc:
        trace = _log(state, "DocumentSummarizer", f"document store unavailable ({exc})")
        return {"result": {"error": str(exc)}, "trace": trace}
    trace = _log(state, "DocumentSummarizer", f"submitted document: {document}")
    return {"result": {"submitted_document": document}, "trace": trace}


def _resolve_pending_id(request, pending: list) -> Optional[int]:
    """The one pending document an id-less sign-off request is about: exactly one
    pending, sharing a word with the request, and every digit-bearing word of the
    request ("q3") appears in its title. Otherwise None (ask which one)."""
    if len(pending) != 1:
        return None
    title = _fuzzy_tokens(pending[0].get("title"))
    words = _fuzzy_tokens(_own_request_text(request))
    if not (words & title) and _REFERENT.search(_own_request_text(request)):
        # "approve it": the Orchestrator's note on what "it" refers to may name the document.
        words = words | _fuzzy_tokens(_referent_context(request))
    if not (words & title):
        return None
    if any(any(c.isdigit() for c in w) and w not in title for w in words):
        return None
    return pending[0]["id"]


def sign_off_node(state: DocumentState, *, document_store: DocumentStore) -> dict:
    p = state["parsed"]
    try:
        if p["document_id"] is None:
            doc_id = _resolve_pending_id(state["request"], document_store.list_documents(status="pending", limit=1000))
            if doc_id is None:
                trace = _log(state, "DocumentSummarizer", "sign-off named no document id and none could be resolved safely")
                return {
                    "result": {"rejected": "I could not tell which document to sign off. Please give the review id (e.g. 'approve document 1')."},
                    "trace": trace,
                }
            p["document_id"] = doc_id
        status_before = None
        if p.get("also_status"):
            try:
                status_before = document_store.get_document(p["document_id"])["status"]
            except DocumentStoreError:
                pass  # unknown id: review_document below reports it
        document = document_store.review_document(p["document_id"], p["decision"], p["notes"])
    except (OSError, json.JSONDecodeError) as exc:
        trace = _log(state, "DocumentSummarizer", f"document store unavailable ({exc})")
        return {"result": {"error": str(exc)}, "trace": trace}
    except DocumentStoreError as exc:
        trace = _log(state, "DocumentSummarizer", f"sign-off rejected ({exc})")
        return {"result": {"rejected": str(exc)}, "trace": trace}
    trace = _log(state, "DocumentSummarizer", f"signed off document: {document}")
    result = {"reviewed_document": document}
    if status_before:
        result["status_before"] = status_before  # read before the write (#123)
    return {"result": result, "trace": trace}


def _shape(documents: list, p: dict, sort: bool = True) -> dict:
    """Newest first, then the cap and the true total of the filtered list (#49, #59)."""
    if sort:
        documents = sort_recent(documents, "created")
    out = capped("documents", documents, MAX_LISTED, p.get("limit"))
    if p.get("count_only"):
        out["count_only"] = True
        out["breakdown"] = {st: sum(1 for d in documents if d["status"] == st) for st in sorted(VALID_STATUSES)}
    return out


def _truncation_notice(result: dict) -> str:
    return truncation_notice(result, "documents", "documents", "narrow by status, type, reviewer or a search term")


def search_node(state: DocumentState, *, document_store: DocumentStore) -> dict:
    p = state["parsed"]
    not_found = None
    sort = True
    try:
        ref = p.get("record_id")
        if p.get("referential"):
            resolved = _resolve_referent(state["request"], document_store.list_documents(limit=None))
            documents = [resolved] if resolved else []
            p["query"] = f"document {resolved['id']}" if resolved else "that document"
            return _search_result(state, p, documents, None, True)
        if ref is None and not p.get("identifier"):
            ref = _referenced_id(p.get("query"), p.get("fuzzy_text"))
        if ref is not None:
            try:
                documents = [document_store.get_document(ref)]
            except DocumentStoreError:
                documents = []
                not_found = f"document #{ref}"
            p["query"] = p.get("query") or f"document {ref}"
        elif p.get("identifier"):
            token = p["identifier"]
            documents = [
                d
                for d in document_store.list_documents(
                    status=p.get("status"), doc_type=p.get("doc_type"), reviewer=p.get("reviewer"), limit=None
                )
                if matches_identifier(token, d["title"], d["notes"])
            ]
            if not documents:
                not_found = f"a document matching '{token}'"
            p["query"] = p.get("query") or token
        elif p.get("fuzzy_text"):
            want = _fuzzy_tokens(p["fuzzy_text"])
            scored = [
                (len(want & _fuzzy_tokens(d["title"])), d)
                for d in document_store.list_documents(limit=None)
            ]
            documents = [d for n, d in sorted(scored, key=lambda x: -x[0]) if n > 0]
            sort = False
            if not want:
                # #52: a bare follow-up ("Is it approved yet?") names nothing to match on; "no documents
                # found" would contradict the tracker, so show the most recent records with their statuses.
                documents = [d for _, d in scored]
                sort = True
            p["query"] = p["fuzzy_text"]
        else:
            documents = document_store.search_documents(
                p["query"], status=p["status"], doc_type=p["doc_type"], reviewer=p["reviewer"], limit=None
            )
            if not documents and p["status"] and _is_status_question(state["request"]):
                # "Is the Q3 log approved?" asks for the status; filtering on the status it asks about
                # hides a pending document (#52). Search again without it; each record shows its own status.
                documents = document_store.search_documents(
                    p["query"], status=None, doc_type=p["doc_type"], reviewer=p["reviewer"], limit=None
                )
                p["status"] = None
    except StoreUnavailable as exc:
        trace = _log(state, "DocumentRetriever", f"document store unavailable ({exc})")
        return {"result": {"error": str(exc)}, "trace": trace}
    return _search_result(state, p, documents, not_found, sort)


def _search_result(state, p, documents, not_found, sort) -> dict:
    result = {
        "query": p["query"],
        "status": p["status"],
        "doc_type": p["doc_type"],
        "reviewer": p["reviewer"],
        **_shape(documents, p, sort),
    }
    if not_found:
        result["not_found"] = not_found
    trace = _log(state, "DocumentRetriever", f"found {result['total']} document(s) matching {p['query']!r}")
    return {"result": result, "trace": trace}


def list_node(state: DocumentState, *, document_store: DocumentStore) -> dict:
    p = state["parsed"]
    try:
        documents = document_store.list_documents(
            status=p["status"], doc_type=p["doc_type"], reviewer=p["reviewer"], limit=None
        )
    except StoreUnavailable as exc:
        trace = _log(state, "DocumentRetriever", f"document store unavailable ({exc})")
        return {"result": {"error": str(exc)}, "trace": trace}
    result = {"status": p["status"], "doc_type": p["doc_type"], "reviewer": p["reviewer"], **_shape(documents, p)}
    trace = _log(state, "DocumentRetriever", f"found {result['total']} document(s)")
    return {"result": result, "trace": trace}


def _document_line(d: dict) -> str:
    case = f", case #{d['case_id']}" if d.get("case_id") else ""
    return f"  • #{d['id']} [{d['status']}, {d['doc_type']}{case}] reviewer {d['reviewer']}: {d['title']}"


def _template_draft(state: DocumentState) -> str:
    """Non-LLM fallback — renders the structured result directly."""
    result = state.get("result", {})
    lines = []
    if "submitted_document" in result:
        d = result["submitted_document"]
        lines.append(f"Submitted document #{d['id']} ('{d['title']}', {d['doc_type']}) to {d['reviewer']} for review.")
    elif "submit_blocked" in result:
        lines.append(_submit_blocked_answer(result["submit_blocked"]))
    elif "reviewed_document" in result:
        d = result["reviewed_document"]
        lines.append(f"Document #{d['id']} ('{d['title']}') is {d['status']} by {d['reviewer']}.")
    elif "rejected" in result:
        lines.append(f"Couldn't sign off that document: {result['rejected']}.")
    elif "documents" in result:
        scope = ""
        if result.get("status"):
            scope += f" with status '{result['status']}'"
        if result.get("doc_type"):
            scope += f" of type {result['doc_type']}"
        if result.get("reviewer"):
            scope += f" for {result['reviewer']}"
        if not result["documents"]:
            if "query" in result:
                lines.append(f"No documents{scope} matching '{result['query']}'.")
            else:
                lines.append(f"No documents{scope}.")
        else:
            lines.append(f"Documents{scope}:")
            lines.extend(_document_line(d) for d in result["documents"])
            if _truncation_notice(result):
                lines.append(_truncation_notice(result))
    else:
        lines.append("Nothing to report.")
    lines.append("(Local demo document review log — nothing was sent to a real reviewer.)")
    return "\n".join(lines)


def _submit_blocked_answer(warning: str) -> str:
    return (
        f"I didn't submit that document for review: {warning}. Check the case id (or open the case first) "
        "and try again. (Local demo document review log — nothing was submitted.)"
    )


def _fixed_answer(result: dict, parsed: dict) -> Optional[str]:
    """Answers decided in code, no model call: a record that isn't there, and counts (#52, #59)."""
    if result.get("not_found"):
        return not_found_answer(result["not_found"], _LOCAL_NOTE)
    if result.get("status_before") and isinstance(result.get("reviewed_document"), dict):
        # #123: "status of that doc? and approve it" must answer both, in order, from the store.
        d = result["reviewed_document"]
        return (
            f"Document #{d['id']} ('{d['title']}') was {result['status_before']} before your request. "
            f"I have now signed it off as {d['status']}; the sign-off is recorded under {d['reviewer']}. {_LOCAL_NOTE}"
        )
    if result.get("count_only"):
        parts = []
        if result.get("status"):
            parts.append(f"with status '{result['status']}'")
        if result.get("doc_type"):
            parts.append(f"of type {result['doc_type']}")
        if result.get("reviewer"):
            parts.append(f"for {result['reviewer']}")
        scope = (" " + " ".join(parts)) if parts else " in total"
        breakdown = None if result.get("status") else result.get("breakdown")
        return f"{count_answer('documents', result['total'], scope, breakdown)} {_LOCAL_NOTE}"
    return None


def synthesize_node(state: DocumentState, *, llm: Chatter) -> dict:
    if "submit_blocked" in state["result"]:
        # Fixed wording, no LLM call: a model must never be able to say "submitted" here.
        trace = _log(state, "DocumentSummarizer", "submit blocked; fixed answer (no LLM call)")
        return {"answer": _submit_blocked_answer(state["result"]["submit_blocked"]), "status": STATUS_REJECTED, "trace": trace}
    if "rejected" in state["result"]:
        # Fixed wording, no LLM call (#48): a refused sign-off must never read like success or "nothing to do".
        trace = _log(state, "DocumentSummarizer", "sign-off rejected; fixed answer (no LLM call)")
        return {"answer": rejected_signoff_answer(state["result"]["rejected"]), "status": STATUS_REJECTED, "trace": trace}
    fixed = _fixed_answer(state["result"], state["parsed"])
    if fixed:
        trace = _log(state, "DocumentSummarizer", "answer decided in code (no LLM call)")
        return {"answer": fixed, "trace": trace}
    try:
        answer = llm.chat(DOCUMENT_SYNTHESIS_SYSTEM_PROMPT, build_synthesis_message(state["parsed"], state["result"]))
        trace = _log(state, "DocumentSummarizer", f"generated via {llm.model_id}")
        answer = strip_unsupported_promises(answer)
        answer = strip_count_claims(answer)
        if not document_answer_matches_result(answer, state["result"], state.get("request", "")):
            # #52: the reply contradicts the tracker (wrong status/approver, or an id not in the result).
            answer = _template_draft(state)
            trace = _log({"trace": trace}, "DocumentSummarizer", "answer contradicted the tracker; replaced with template")
        elif "documents" in state["result"] and _truncation_notice(state["result"]):
            # Code guarantee: a cut list is never presented as the whole list (#49).
            answer = f"{answer}\n{_truncation_notice(state['result'])}"
    except ChatterUnavailable as exc:
        answer = _template_draft(state)
        trace = _log(state, "DocumentSummarizer", f"LLM unavailable ({exc}); using template fallback")
    return {"answer": answer, "trace": trace}


class DocumentAgentGraph:
    def __init__(
        self,
        llm: Optional[Chatter] = None,
        store: Optional[DocumentStore] = None,
        case_store: Optional[CaseStore] = None,
    ):
        self.llm = llm or _default_llm()
        self.store = store or DocumentStore()
        self.case_store = case_store
        self.langfuse_handler = _get_langfuse_handler()
        self.app = self._build_graph()

    def _build_graph(self):
        graph = StateGraph(DocumentState)
        store = self.store
        graph.add_node("parse_request", lambda s: parse_request_node(s, llm=self.llm))
        graph.add_node("parse_error", parse_error_node)
        graph.add_node("store_error", store_error_node)
        graph.add_node("submit", lambda s: submit_node(s, document_store=store, case_store=self.case_store))
        graph.add_node("sign_off", lambda s: sign_off_node(s, document_store=store))
        graph.add_node("search", lambda s: search_node(s, document_store=store))
        graph.add_node("list", lambda s: list_node(s, document_store=store))
        graph.add_node("synthesize", lambda s: synthesize_node(s, llm=self.llm))

        graph.set_entry_point("parse_request")
        graph.add_conditional_edges(
            "parse_request",
            route_after_parse,
            {
                "submit": "submit",
                "sign_off": "sign_off",
                "search": "search",
                "list": "list",
                "parse_error": "parse_error",
            },
        )
        graph.add_edge("parse_error", END)
        graph.add_edge("store_error", END)
        for node in ("submit", "sign_off", "search", "list"):
            graph.add_conditional_edges(
                node, route_after_store_op, {"synthesize": "synthesize", "store_error": "store_error"}
            )
        graph.add_edge("synthesize", END)
        return graph.compile()

    def handle(self, request: str, read_only: bool = False, original_query: Optional[str] = None) -> SimpleNamespace:
        with _traced_invocation(self.langfuse_handler, "DocumentAgentGraph", ["document"], {"request": request}) as (
            config,
            set_answer,
        ):
            final_state = self.app.invoke(
                {"request": request, "original_query": original_query or "", "read_only": read_only, "trace": []},
                config=config,
            )
            set_answer(final_state.get("answer"))
        return SimpleNamespace(**{"status": STATUS_OK, **final_state})


if __name__ == "__main__":
    agent = DocumentAgentGraph()
    result = agent.handle("submit the Q3 HIPAA access log for review")
    print("\n".join(result.trace))
    print("\n--- ANSWER ---\n")
    print(result.answer)
