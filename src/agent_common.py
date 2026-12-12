"""Shared, framework-level helpers reused by every agent in this repo —
currently `agents.py`'s ComplianceAgentGraph and `research_agent.py`'s
ResearchAgentGraph, and meant to be reused by whatever agent comes next
(Email, Calendar — see CLAUDE.md's "Target end product" for the planned
multi-agent roster). Extracted here once a second agent needed the exact
same ~15-line provider-selection logic and trace-logging helper, rather
than copying a third time — see the "three similar lines" rule in
CLAUDE.md's Conventions for why this wasn't done after just the first
duplicate.

Each agent module re-exports what it needs under its own existing name
(e.g. `agents.py` does `from agent_common import default_llm as
_default_llm`) so nothing calling into an agent module's own public
interface has to change because of this extraction. `get_langfuse_handler`/
`traced_invocation`/`flush_langfuse` (Langfuse tracing/observability,
opt-in via env vars) follow the same re-export convention as
`_get_langfuse_handler`/`_traced_invocation`/`_flush_langfuse`.
"""
import os
import re
from contextlib import contextmanager
from typing import List, Union

from bedrock_llm import BedrockSummarizer
from groq_llm import GroqSummarizer
from openai_llm import OpenAISummarizer
from anthropic_llm import AnthropicSummarizer

LLMProvider = Union[BedrockSummarizer, GroqSummarizer, OpenAISummarizer, AnthropicSummarizer]


def default_llm(default="bedrock") -> LLMProvider:
    """Which LLM provider an agent builds by default when no explicit
    `llm=` override is passed — "bedrock" (Amazon Nova Micro) or "groq"
    (an open-weight model, no AWS cost) or "openai" (billed OpenAI API, default
    gpt-4.1-mini; set OPENAI_API_KEY) or "anthropic" (billed direct
    Anthropic API, default claude-sonnet-5-5; set ANTHROPIC_API_KEY), chosen via the LLM_PROVIDER env
    var. Read fresh on every call, not cached at import time, so
    switching it between agent instances in the same process (tests
    included) actually takes effect. Shared by every agent — see
    bedrock-llm-integration and edit-research-agent skills for the two
    providers' per-method contracts (.summarize()/.respond_ungrounded()
    for the compliance agent, .chat() for the research agent)."""
    provider = os.environ.get("LLM_PROVIDER", default).lower()
    if provider == "groq":
        return GroqSummarizer()
    if provider == "openai":
        return OpenAISummarizer()
    if provider == "anthropic":
        return AnthropicSummarizer()
    if provider != "bedrock":
        raise ValueError(
            f"Unknown LLM_PROVIDER={provider!r} — expected 'bedrock', 'groq', 'openai' or 'anthropic'"
        )
    return BedrockSummarizer()


def log_step(state: dict, agent: str, note: str) -> List[str]:
    """Appends a `"[{agent}] {note}"` line to a *copy* of state["trace"]
    (never mutates state in place — every node function returns this as
    part of its partial-update dict). Shared across agents so every
    agent's reasoning trace reads the same way in the CLI/UI."""
    trace = list(state.get("trace", []))
    trace.append(f"[{agent}] {note}")
    return trace


def get_langfuse_handler():
    """Builds a Langfuse LangChain `CallbackHandler` for tracing one
    agent's graph invocation, or returns `None` when tracing isn't
    configured/available — every agent then runs exactly as it did
    before this integration existed. Read fresh on every call (not
    cached), same rationale as `default_llm()`: lets tests toggle the
    env vars between agent instances in the same process.

    Requires `LANGFUSE_PUBLIC_KEY`/`LANGFUSE_SECRET_KEY`;
    `LANGFUSE_BASE_URL` (or the older `LANGFUSE_HOST` name) defaults to
    Langfuse Cloud if unset. This is the Python SDK v5 API —
    `from langfuse.langchain import CallbackHandler`, no constructor
    args — not the deprecated v2 `langfuse.callback.CallbackHandler`:
    `CallbackHandler()` reads the singleton `Langfuse` client
    (`langfuse.get_client()`), which itself reads those three env vars
    directly, so nothing here needs to pass them through by hand. The
    `langfuse` package is an opt-in extra (like `groq`) — not in
    requirements.txt — so an agent that hasn't installed it still runs
    untraced rather than failing."""
    public_key = os.environ.get("LANGFUSE_PUBLIC_KEY")
    secret_key = os.environ.get("LANGFUSE_SECRET_KEY")
    if not public_key or not secret_key:
        return None
    try:
        from langfuse.langchain import CallbackHandler
    except ImportError:
        return None
    return CallbackHandler()


@contextmanager
def traced_invocation(handler, name: str, tags: List[str], input_data: dict):
    """Wraps one agent's graph invocation so its Langfuse trace gets a
    clean root input/output — just `input_data` (e.g. `{"query": ...}`)
    and the final answer — instead of a raw dump of the whole LangGraph
    state dict (internal fields like `trace`/`evidence`/`intent`
    included). Passing `config={"callbacks": [handler]}` to `.invoke()`
    alone derives the trace's input/output from that raw state dict,
    which the Langfuse best-practices doc explicitly calls out as the
    wrong default — see "Choose meaningful input and output" in
    .claude/skills/langfuse/references/instrumentation.md (and
    https://langfuse.com/docs/observability/best-practices). Opening a
    manual root span first and setting its input/output directly fixes
    that; spans the LangChain `CallbackHandler` creates during the
    `.invoke()` call nest under it automatically (OpenTelemetry context
    propagation) and `propagate_attributes(trace_name=..., tags=...)`
    applies `name`/`tags` to the whole trace, not just this one span.

    Yields `(config, set_answer)`: pass `config` to `.invoke(..., config=
    config)`, then call `set_answer(final_state["answer"])` once the
    graph invocation returns. When `handler` is `None` (tracing isn't
    configured), yields `(None, no-op)` so every agent's `.handle()`
    runs exactly as it did before this existed.

    **Nested dispatch** (e.g. `OrchestratorGraph.dispatch_node` calling
    a domain agent's own `.handle()` as a subtask): that domain agent's
    `.invoke()` is already running inside the Orchestrator's own
    Langfuse-instrumented call stack, via LangChain's *own* ambient
    callback inheritance — a separate mechanism from the OTEL span
    nesting mentioned above, and one that follows LangChain's own
    run-id lineage (parented on whichever LangChain-created run is
    currently executing, e.g. the Orchestrator's `dispatch` node), not
    "whichever OTEL span is currently open." Two consequences, both
    found via a real trace-tree audit (see git history/PR description
    for the before/after):

    1. Passing a *second*, freshly-built `{"callbacks": [handler]}` on
       top of that inherited one makes LangChain fire the same node
       events through both callback-handler instances, double-
       recording every step as duplicate, incorrectly-flattened
       observations.
    2. Opening a manual OTEL span here (as the top-level case below
       does, to get a clean input/output) does NOT make that span the
       nested graph's parent — LangChain's ambient inheritance can't
       see it, so the manual span would show up as a disconnected
       sibling instead of actually wrapping anything.

    So when `langfuse.get_current_observation_id()` shows we're
    already inside an active trace, this skips both: no manual span,
    no fresh `callbacks`, same no-op `(None, no-op)` as the `handler is
    None` case — the ambient inheritance alone traces the nested graph,
    correctly nested under the Orchestrator's own `dispatch` node,
    exactly once. Only the true top-level call (no active observation
    yet) gets the manual span, the fresh `{"callbacks": [handler]}`,
    and the `propagate_attributes(trace_name=..., tags=...)` that start
    the trace itself."""
    if handler is None:
        yield None, lambda answer: None
        return
    from langfuse import get_client, propagate_attributes

    langfuse = get_client()
    if langfuse.get_current_observation_id() is not None:
        yield None, lambda answer: None
        return

    with propagate_attributes(trace_name=name, tags=tags):
        with langfuse.start_as_current_observation(
            as_type="span", name=name, input=input_data
        ) as root_span:

            def set_answer(answer):
                root_span.update(output={"answer": answer})

            yield {"callbacks": [handler]}, set_answer


@contextmanager
def traced_generation(name: str, model: str, input_data):
    """Wraps one raw (non-LangChain-`Runnable`) LLM SDK call so it shows up
    in Langfuse as a proper `generation` observation — model name, input,
    output, and token usage — instead of being invisible to tracing.

    Exists because `GroqSummarizer` (src/groq_llm.py) calls the `groq` SDK
    directly rather than through a LangChain `Runnable`, so the ambient
    `CallbackHandler` that captures `BedrockSummarizer` (via
    `ChatBedrockConverse`) automatically has nothing to attach to for Groq
    calls — see README.md's "Honest limitations" entry on this gap.
    `traced_invocation()` above instruments whole *graph* invocations;
    this instruments one *model* call, nested under whatever graph-node
    span is currently active (OTEL context propagation handles the
    nesting automatically — no "already inside a trace" check needed
    here, unlike `traced_invocation`, since a generation should always be
    recorded as its own observation, never skipped as a duplicate).

    Yields a Langfuse generation object to call `.update(output=...,
    usage_details={"input": ..., "output": ..., "total": ...})` on once
    the SDK response is in hand, or `None` when tracing isn't configured
    (same `LANGFUSE_PUBLIC_KEY`/`SECRET_KEY` gate as `get_langfuse_handler()`
    and `flush_langfuse()`) — callers must check for `None` before calling
    `.update()`."""
    public_key = os.environ.get("LANGFUSE_PUBLIC_KEY")
    secret_key = os.environ.get("LANGFUSE_SECRET_KEY")
    if not public_key or not secret_key:
        yield None
        return
    try:
        from langfuse import get_client
    except ImportError:
        yield None
        return

    langfuse = get_client()
    with langfuse.start_as_current_observation(
        as_type="generation", name=name, model=model, input=input_data
    ) as generation:
        yield generation


def flush_langfuse():
    """Flushes any buffered Langfuse events — the SDK sends them
    asynchronously in the background, so a short-lived CLI script
    (demo.py and friends) that exits right after its one `.handle()`
    call can lose its trace without an explicit flush first. No-op
    (and no `langfuse` import at all) when tracing isn't configured,
    same gate as `get_langfuse_handler()`. Long-running processes
    (the Streamlit UI) don't need this — the background sender flushes
    on its own interval for as long as the process stays alive."""
    if not os.environ.get("LANGFUSE_PUBLIC_KEY") or not os.environ.get("LANGFUSE_SECRET_KEY"):
        return
    try:
        from langfuse import get_client
    except ImportError:
        return
    get_client().flush()


# Structured per-agent outcome returned on every action agent's `.handle()`
# result (`.status`), consumed by OrchestratorGraph.dispatch_node to skip
# dependent subtasks. "ok" = request carried out (including a plain "no
# results"); "failed" = could not act (unparseable request, store down,
# crash); "rejected" = understood but deliberately refused (blocked send/
# submit, bad case id). Agents that don't set it default to "ok".
STATUS_OK = "ok"
STATUS_FAILED = "failed"
STATUS_REJECTED = "rejected"


# Issue #38: models sometimes leave template placeholders ("[Your Name]") in
# prose they write. Narrow on purpose (only the placeholder-shaped words, and
# never a markdown link "[text](url)") so a citation or link label survives.
_PROSE_PLACEHOLDER = re.compile(
    r"\[\s*(?:your|insert|recipient|sender|name|my|company|date|title)\b[A-Za-z0-9 '’/.\-]{0,40}\](?!\()",
    re.IGNORECASE,
)


def cut_at_boundary(text: str, limit: int) -> str:
    """`text` cut to at most `limit` chars at a clean boundary: never inside a
    word (so never inside a URL), preferring a line or sentence end in the
    back half. Text already within the limit is returned unchanged."""
    text = text or ""
    if len(text) <= limit:
        return text
    head = text[:limit]
    if not text[limit].isspace():  # the limit lands inside a token: drop it
        head = head.rsplit(None, 1)[0] if len(head.split()) > 1 else ""
    ends = [m.end() for m in re.finditer(r"[.!?](?=\s)|\n", head)]
    if ends and ends[-1] >= limit // 2:
        head = head[: ends[-1]]
    return head.rstrip()


def strip_prose_placeholders(text: str) -> str:
    """Remove unfilled "[Your Name]"-style placeholders from model prose."""
    if not text:
        return text
    cleaned = _PROSE_PLACEHOLDER.sub("", text)
    if cleaned == text:
        return text
    cleaned = re.sub(r"[ \t]+\n", "\n", cleaned)
    return re.sub(r"\n{3,}", "\n\n", cleaned).strip()


# A "showing N of M" count the model wrote itself (#49: invented even on
# single-case update answers). Counts are only ever emitted by code, so any
# such claim is stripped from every LLM answer. Handles "(Note: Showing 1 of
# 1)", "(showing 1 of 1 case)" and a bare "Showing 5 of 6 cases." sentence.
_SHOWING_PAREN = re.compile(r"\(\s*(?:note:\s*)?showing\s+(?:all\s+)?\d+\s+of\s+\d+[^)\n]*\)", re.IGNORECASE)
_SHOWING_BARE = re.compile(r"showing\s+(?:all\s+)?\d+\s+of\s+\d+[^.\n]*\.?", re.IGNORECASE)


def strip_count_claims(answer: str) -> str:
    cleaned = _SHOWING_BARE.sub("", _SHOWING_PAREN.sub("", answer))
    cleaned = re.sub(r"[ \t]+\n", "\n", cleaned)
    return re.sub(r"\n{3,}", "\n\n", cleaned).strip()


# Issue #30: a follow-up ("reply to that one", "the second meeting") only makes
# sense with the turn before it. The Orchestrator hands the calendar/email
# agents that one earlier turn as plain text (`context`); the agent's own parse
# may use it, but only through a field whose quoted words are checked in code
# against the text (`quote_in`), so context can never invent a value.
def context_block(context) -> str:
    """The earlier turn as a prompt block, or "" when there is none."""
    text = context.strip() if isinstance(context, str) else ""
    if not text:
        return ""
    return f"Earlier conversation (only for resolving what the request refers to):\n{text}\n\n"


def as_text(value) -> str:
    """A parse field that should be a string, as a string. Models sometimes
    return a list (keywords, paragraphs) or null: a list of strings is joined
    with spaces, anything else that is not a string becomes "". Never raises."""
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        return " ".join(v.strip() for v in value if isinstance(v, str) and v.strip())
    return ""


def quote_in(quote, *texts) -> bool:
    """True if `quote` (non-empty) is a substring of any of `texts`, ignoring
    case and whitespace differences. Never raises."""
    norm = lambda s: " ".join(str(s or "").casefold().split())  # noqa: E731
    q = norm(quote)
    return bool(q) and any(q in norm(t) for t in texts)
