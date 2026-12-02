"""Email agent — a fifth, fully independent domain agent alongside
agents.py's ComplianceAgentGraph, research_agent.py's
ResearchAgentGraph, and calendar_agent.py's CalendarAgentGraph (see
.claude/skills/edit-email-agent). Scope confirmed with the user before
this was built: a **local-simulation** mailbox (src/email_store.py —
JSON-file-backed, no OAuth/real email API) with a **send/search/list**
capability — parse a natural-language request, act on the local
mailbox, and reply.

Given a request like "send Jane an email about the Q3 numbers",
"search my inbox for the Q3 report", or "what's in my sent folder", it
classifies the intent and extracts recipient/subject/body/query/folder
in one LLM call, acts on EmailStore, and synthesizes a natural reply.

Graph shape:

    parse_request --[intent=send]----> send_email -----[ok]----> synthesize --> END
    parse_request --[intent=search]---> search_emails --[ok]----> synthesize --> END
    parse_request --[intent=list]-----> list_emails ----[ok]----> synthesize --> END
    parse_request --[parse failed / unknown intent]--> parse_error ---> END
    (any mailbox-touching node, on a corrupted/unreadable store) --[store error]--> store_error --> END

Deliberately does NOT share agents.py's/research_agent.py's/
calendar_agent.py's state or node functions, but DOES share
agent_common.py's default_llm()/log_step()/Langfuse helpers (as
`_default_llm`/`_log`/etc. here, same names every other agent uses),
and the `.chat()` method BedrockSummarizer/GroqSummarizer already
expose — no new LLM method needed.
"""
import json
from types import SimpleNamespace
from typing import List, Optional, TypedDict, Union

from langgraph.graph import END, StateGraph

from agent_common import STATUS_FAILED, STATUS_OK
from agent_common import default_llm as _default_llm
from agent_common import get_langfuse_handler as _get_langfuse_handler
from agent_common import log_step as _log
from agent_common import traced_invocation as _traced_invocation
from bedrock_llm import BedrockSummarizer, BedrockUnavailable
from email_prompts import (
    EMAIL_SYNTHESIS_SYSTEM_PROMPT,
    PARSE_REQUEST_SYSTEM_PROMPT,
    build_parse_request_message,
    build_synthesis_message,
)
from email_store import EmailStore, EmailStoreError
from groq_llm import GroqSummarizer, GroqUnavailable

Chatter = Union[BedrockSummarizer, GroqSummarizer]
ChatterUnavailable = (BedrockUnavailable, GroqUnavailable)
# A corrupted/unreadable data/emails.json (OSError, bad JSON) or a
# malformed store request (EmailStoreError) — distinct from
# ChatterUnavailable, but handled the same way: degrade to a static
# answer, never crash .handle(). Mirrors calendar_agent.py's
# StoreUnavailable convention.
StoreUnavailable = (OSError, json.JSONDecodeError, EmailStoreError)

VALID_INTENTS = {"send", "search", "list"}
VALID_FOLDERS = {"inbox", "sent"}
DEMO_FROM_ADDRESS = "me@example.com"


class EmailState(TypedDict, total=False):
    request: str
    parsed: dict
    result: dict
    answer: str
    status: str
    trace: List[str]


# --- Node functions ---------------------------------------------------------


def parse_request_node(state: EmailState, *, llm: Chatter) -> dict:
    try:
        raw = llm.chat(PARSE_REQUEST_SYSTEM_PROMPT, build_parse_request_message(state["request"]))
        parsed = json.loads(raw)
        if parsed.get("intent") not in VALID_INTENTS:
            raise ValueError(f"malformed parse result: {parsed!r}")
        if parsed["intent"] == "send" and not parsed.get("to"):
            raise ValueError(f"'send' request named no recipient: {parsed!r}")
    except (BedrockUnavailable, GroqUnavailable, ValueError, json.JSONDecodeError) as exc:
        # Nothing structured to route on — covers both "the LLM call
        # itself failed" and "it returned something we can't act on."
        # Same "don't let a bad parse guess further downstream"
        # principle as calendar_agent.py's parse_request_node.
        parsed = {"intent": "unavailable", "error": str(exc)}
        trace = _log(state, "EmailOrchestrator", f"parse failed ({exc})")
        return {"parsed": parsed, "trace": trace}

    parsed.setdefault("to", "")
    parsed.setdefault("subject", "")
    parsed.setdefault("body", "")
    parsed.setdefault("query", "")
    folder = parsed.get("folder") or "inbox"
    parsed["folder"] = folder if folder in VALID_FOLDERS else "inbox"
    trace = _log(state, "EmailOrchestrator", f"parsed -> {parsed}")
    return {"parsed": parsed, "trace": trace}


def route_after_parse(state: EmailState) -> str:
    intent = state["parsed"].get("intent")
    if intent in VALID_INTENTS:
        return intent
    return "parse_error"


def parse_error_node(state: EmailState) -> dict:
    error = state["parsed"].get("error", "unknown")
    # The raw parse error goes to the trace only, not the user-facing answer.
    answer = (
        "I couldn't understand that email request well enough to act on it. "
        "Could you rephrase it, naming a recipient for a send request?"
    )
    trace = _log(state, "EmailSummarizer", f"parse error ({error}) — static fallback answer")
    return {"answer": answer, "status": STATUS_FAILED, "trace": trace}


def store_error_node(state: EmailState) -> dict:
    # Mirrors calendar_agent.py's store_error_node: a store failure
    # means there's nothing structured left to synthesize a reply from,
    # so go straight to a static answer rather than attempting the
    # synthesize LLM call.
    error = state["result"].get("error", "unknown")
    answer = (
        "I couldn't reach the local mailbox store, so I can't send or look up email right now "
        f"(reason: {error}). Please try again in a moment."
    )
    trace = _log(state, "EmailSummarizer", "mailbox store error — static fallback answer")
    return {"answer": answer, "status": STATUS_FAILED, "trace": trace}


def route_after_store_op(state: EmailState) -> str:
    return "store_error" if "error" in state["result"] else "synthesize"


def send_email_node(state: EmailState, *, email_store: EmailStore) -> dict:
    parsed = state["parsed"]
    try:
        email = email_store.create_email(
            "sent", parsed["to"], DEMO_FROM_ADDRESS, parsed["subject"], parsed["body"]
        )
    except StoreUnavailable as exc:
        trace = _log(state, "EmailSummarizer", f"mailbox store unavailable ({exc})")
        return {"result": {"error": str(exc)}, "trace": trace}
    trace = _log(state, "EmailSummarizer", f"sent email: {email}")
    return {"result": {"sent_email": email}, "trace": trace}


def search_emails_node(state: EmailState, *, email_store: EmailStore) -> dict:
    parsed = state["parsed"]
    try:
        emails = email_store.search_emails(parsed["query"], folder=parsed["folder"])
    except StoreUnavailable as exc:
        trace = _log(state, "EmailRetriever", f"mailbox store unavailable ({exc})")
        return {"result": {"error": str(exc)}, "trace": trace}
    trace = _log(state, "EmailRetriever", f"found {len(emails)} email(s) matching {parsed['query']!r}")
    return {"result": {"query": parsed["query"], "folder": parsed["folder"], "emails": emails}, "trace": trace}


def list_emails_node(state: EmailState, *, email_store: EmailStore) -> dict:
    parsed = state["parsed"]
    try:
        emails = email_store.list_emails(folder=parsed["folder"])
    except StoreUnavailable as exc:
        trace = _log(state, "EmailRetriever", f"mailbox store unavailable ({exc})")
        return {"result": {"error": str(exc)}, "trace": trace}
    trace = _log(state, "EmailRetriever", f"found {len(emails)} email(s) in {parsed['folder']}")
    return {"result": {"folder": parsed["folder"], "emails": emails}, "trace": trace}


def _template_draft(state: EmailState) -> str:
    """Non-LLM fallback — branches on which structured result field is
    present, same "render the structured data directly" pattern as
    calendar_agent.py's/research_agent.py's own _template_draft."""
    result = state.get("result", {})
    lines = []
    if "sent_email" in result:
        e = result["sent_email"]
        lines.append(f"Sent '{e['subject']}' to {e['to']}.")
    elif "emails" in result:
        folder = result["folder"]
        if not result["emails"]:
            if "query" in result:
                lines.append(f"No emails in {folder} matching '{result['query']}'.")
            else:
                lines.append(f"No emails in {folder}.")
        else:
            lines.append(f"Emails in {folder}:")
            for e in result["emails"]:
                lines.append(f"  • [{e['timestamp']}] {e['subject']} (from {e['from']} to {e['to']})")
    else:
        lines.append("Nothing to report.")
    lines.append("(Local demo mailbox — not connected to a real email account.)")
    return "\n".join(lines)


def synthesize_node(state: EmailState, *, llm: Chatter) -> dict:
    try:
        answer = llm.chat(EMAIL_SYNTHESIS_SYSTEM_PROMPT, build_synthesis_message(state["parsed"], state["result"]))
        trace = _log(state, "EmailSummarizer", f"generated via {llm.model_id}")
    except ChatterUnavailable as exc:
        answer = _template_draft(state)
        trace = _log(state, "EmailSummarizer", f"LLM unavailable ({exc}); using template fallback")
    return {"answer": answer, "trace": trace}


class EmailAgentGraph:
    def __init__(self, llm: Optional[Chatter] = None, email_store: Optional[EmailStore] = None):
        self.llm = llm or _default_llm()
        self.email_store = email_store or EmailStore()
        self.langfuse_handler = _get_langfuse_handler()
        self.app = self._build_graph()

    def _build_graph(self):
        graph = StateGraph(EmailState)
        graph.add_node("parse_request", lambda s: parse_request_node(s, llm=self.llm))
        graph.add_node("parse_error", parse_error_node)
        graph.add_node("store_error", store_error_node)
        graph.add_node("send", lambda s: send_email_node(s, email_store=self.email_store))
        graph.add_node("search", lambda s: search_emails_node(s, email_store=self.email_store))
        graph.add_node("list", lambda s: list_emails_node(s, email_store=self.email_store))
        graph.add_node("synthesize", lambda s: synthesize_node(s, llm=self.llm))

        graph.set_entry_point("parse_request")
        graph.add_conditional_edges(
            "parse_request",
            route_after_parse,
            {"send": "send", "search": "search", "list": "list", "parse_error": "parse_error"},
        )
        graph.add_edge("parse_error", END)
        graph.add_edge("store_error", END)
        graph.add_conditional_edges("send", route_after_store_op, {"synthesize": "synthesize", "store_error": "store_error"})
        graph.add_conditional_edges("search", route_after_store_op, {"synthesize": "synthesize", "store_error": "store_error"})
        graph.add_conditional_edges("list", route_after_store_op, {"synthesize": "synthesize", "store_error": "store_error"})
        graph.add_edge("synthesize", END)
        return graph.compile()

    def handle(self, request: str) -> SimpleNamespace:
        with _traced_invocation(
            self.langfuse_handler, "EmailAgentGraph", ["email"], {"request": request}
        ) as (config, set_answer):
            final_state = self.app.invoke({"request": request, "trace": []}, config=config)
            set_answer(final_state.get("answer"))
        return SimpleNamespace(**{"status": STATUS_OK, **final_state})


if __name__ == "__main__":
    agent = EmailAgentGraph()
    result = agent.handle("send Jane an email about the Q3 numbers")
    print("\n".join(result.trace))
    print("\n--- ANSWER ---\n")
    print(result.answer)
