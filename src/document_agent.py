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
from pathlib import Path
from types import SimpleNamespace
from typing import List, Optional, TypedDict, Union

from langgraph.graph import END, StateGraph

from agent_common import default_llm as _default_llm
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

Chatter = Union[BedrockSummarizer, GroqSummarizer]
ChatterUnavailable = (BedrockUnavailable, GroqUnavailable)
# A corrupted/unreadable data/documents.json (OSError, bad JSON) or a
# malformed store request (DocumentStoreError) — degrade to a static
# answer, never crash .handle().
StoreUnavailable = (OSError, json.JSONDecodeError, DocumentStoreError)

VALID_INTENTS = {"submit", "sign_off", "search", "list"}


class DocumentState(TypedDict, total=False):
    request: str
    parsed: dict
    result: dict
    answer: str
    trace: List[str]


def _clean(value, valid: set):
    return value if value in valid else None


def _optional_int(value):
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def parse_request_node(state: DocumentState, *, llm: Chatter) -> dict:
    try:
        raw = llm.chat(PARSE_REQUEST_SYSTEM_PROMPT, build_parse_request_message(state["request"]))
        parsed = json.loads(raw)
        intent = parsed.get("intent")
        if intent not in VALID_INTENTS:
            raise ValueError(f"malformed parse result: {parsed!r}")
        if intent == "submit" and not (parsed.get("title") or "").strip():
            raise ValueError(f"'submit' request had no title: {parsed!r}")
        if intent == "sign_off":
            try:
                parsed["document_id"] = int(parsed.get("document_id"))
            except (TypeError, ValueError):
                raise ValueError(f"'sign_off' request named no document id: {parsed!r}")
            if parsed.get("decision") not in VALID_DECISIONS:
                raise ValueError(f"'sign_off' request had no approve/reject decision: {parsed!r}")
    except (BedrockUnavailable, GroqUnavailable, ValueError, json.JSONDecodeError, AttributeError) as exc:
        parsed = {"intent": "unavailable", "error": str(exc)}
        trace = _log(state, "DocumentOrchestrator", f"parse failed ({exc})")
        return {"parsed": parsed, "trace": trace}

    parsed["title"] = (parsed.get("title") or "").strip()
    parsed["notes"] = parsed.get("notes") or ""
    parsed["query"] = parsed.get("query") or ""
    parsed["doc_type"] = _clean(parsed.get("doc_type"), VALID_DOC_TYPES)
    parsed["status"] = _clean(parsed.get("status"), VALID_STATUSES)
    parsed["reviewer"] = normalize_reviewer(parsed.get("reviewer"))
    parsed["case_id"] = _optional_int(parsed.get("case_id"))
    trace = _log(state, "DocumentOrchestrator", f"parsed -> {parsed}")
    return {"parsed": parsed, "trace": trace}


def route_after_parse(state: DocumentState) -> str:
    intent = state["parsed"].get("intent")
    return intent if intent in VALID_INTENTS else "parse_error"


def parse_error_node(state: DocumentState) -> dict:
    error = state["parsed"].get("error", "unknown")
    answer = (
        "I couldn't understand that document review request well enough to act on it. "
        "Could you rephrase it — what record or access log to submit for review, or a "
        "document number to approve or reject? You can also ask me to search or list documents."
    )
    trace = _log(state, "DocumentSummarizer", f"parse error ({error}) — static fallback answer")
    return {"answer": answer, "trace": trace}


def store_error_node(state: DocumentState) -> dict:
    error = state["result"].get("error", "unknown")
    answer = (
        "I couldn't reach the local document review log, so I can't submit or look up documents right now "
        f"(reason: {error}). Please try again in a moment."
    )
    trace = _log(state, "DocumentSummarizer", "document store error — static fallback answer")
    return {"answer": answer, "trace": trace}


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
    try:
        document = document_store.submit_document(
            p["title"], p["doc_type"] or "other", reviewer=p["reviewer"], notes=p["notes"], case_id=p["case_id"]
        )
    except StoreUnavailable as exc:
        trace = _log(state, "DocumentSummarizer", f"document store unavailable ({exc})")
        return {"result": {"error": str(exc)}, "trace": trace}
    result = {"submitted_document": document}
    warning = _case_warning(p["case_id"], case_store)
    if warning:
        result["case_warning"] = warning
    trace = _log(state, "DocumentSummarizer", f"submitted document: {document}")
    if warning:
        trace = trace + [f"[DocumentSummarizer] case warning: {warning}"]
    return {"result": result, "trace": trace}


def sign_off_node(state: DocumentState, *, document_store: DocumentStore) -> dict:
    p = state["parsed"]
    try:
        document = document_store.review_document(p["document_id"], p["decision"], p["notes"])
    except (OSError, json.JSONDecodeError) as exc:
        trace = _log(state, "DocumentSummarizer", f"document store unavailable ({exc})")
        return {"result": {"error": str(exc)}, "trace": trace}
    except DocumentStoreError as exc:
        trace = _log(state, "DocumentSummarizer", f"sign-off rejected ({exc})")
        return {"result": {"rejected": str(exc)}, "trace": trace}
    trace = _log(state, "DocumentSummarizer", f"signed off document: {document}")
    return {"result": {"reviewed_document": document}, "trace": trace}


def search_node(state: DocumentState, *, document_store: DocumentStore) -> dict:
    p = state["parsed"]
    try:
        documents = document_store.search_documents(
            p["query"], status=p["status"], doc_type=p["doc_type"], reviewer=p["reviewer"]
        )
    except StoreUnavailable as exc:
        trace = _log(state, "DocumentRetriever", f"document store unavailable ({exc})")
        return {"result": {"error": str(exc)}, "trace": trace}
    trace = _log(state, "DocumentRetriever", f"found {len(documents)} document(s) matching {p['query']!r}")
    return {
        "result": {
            "query": p["query"],
            "status": p["status"],
            "doc_type": p["doc_type"],
            "reviewer": p["reviewer"],
            "documents": documents,
        },
        "trace": trace,
    }


def list_node(state: DocumentState, *, document_store: DocumentStore) -> dict:
    p = state["parsed"]
    try:
        documents = document_store.list_documents(status=p["status"], doc_type=p["doc_type"], reviewer=p["reviewer"])
    except StoreUnavailable as exc:
        trace = _log(state, "DocumentRetriever", f"document store unavailable ({exc})")
        return {"result": {"error": str(exc)}, "trace": trace}
    trace = _log(state, "DocumentRetriever", f"found {len(documents)} document(s)")
    return {
        "result": {
            "status": p["status"],
            "doc_type": p["doc_type"],
            "reviewer": p["reviewer"],
            "documents": documents,
        },
        "trace": trace,
    }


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
        if result.get("case_warning"):
            lines.append(f"Warning: {result['case_warning']} (the document was still submitted).")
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
    else:
        lines.append("Nothing to report.")
    lines.append("(Local demo document review log — nothing was sent to a real reviewer.)")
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
    if lines[-1].strip().lower().lstrip("(").startswith(("local demo", "this is a local demo", "this is just a local demo")):
        return "\n".join(lines[:-1] + [note, lines[-1]])
    return answer.rstrip() + "\n" + note


def synthesize_node(state: DocumentState, *, llm: Chatter) -> dict:
    try:
        answer = llm.chat(DOCUMENT_SYNTHESIS_SYSTEM_PROMPT, build_synthesis_message(state["parsed"], state["result"]))
        trace = _log(state, "DocumentSummarizer", f"generated via {llm.model_id}")
        # The model is asked to mention a case_warning but may not — the
        # user must always see it.
        warning = state["result"].get("case_warning")
        if warning and not _mentions_warning(answer):
            answer = _insert_before_disclaimer(answer, f"Note: {warning} — the document was still submitted.")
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

    def handle(self, request: str) -> SimpleNamespace:
        with _traced_invocation(self.langfuse_handler, "DocumentAgentGraph", ["document"], {"request": request}) as (
            config,
            set_answer,
        ):
            final_state = self.app.invoke({"request": request, "trace": []}, config=config)
            set_answer(final_state.get("answer"))
        return SimpleNamespace(**final_state)


if __name__ == "__main__":
    agent = DocumentAgentGraph()
    result = agent.handle("submit the Q3 HIPAA access log for review")
    print("\n".join(result.trace))
    print("\n--- ANSWER ---\n")
    print(result.answer)
