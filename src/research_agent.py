"""Research agent — a second, fully independent LangGraph agent alongside
agents.py's ComplianceAgentGraph (the first of what will become several
agents sharing this codebase — see .claude/skills/edit-research-agent).

Given a document (PDF/text — a resume, for example) and/or a topic/
question, it extracts up to 3 concrete things worth researching, looks
each one up on the open web (via web_search.py's WebSearcher, free, no
API key), and synthesizes one report with sources. Gracefully degrades
to query-only (the query itself is the one topic — no extraction LLM
call needed) or document-only (topics extracted from the document alone)
when only one input is given.

Graph shape:

    intake --[document given]--> parse_document --> extract_topics
           --[query only]------------------------------^
    extract_topics -> web_research -> synthesize -> END

Deliberately does NOT share agents.py's ComplianceState or node
functions, but DOES share agent_common.py's default_llm()/log_step()
helpers (as `_default_llm`/`_log` here, same names as before this was
extracted — see agent_common.py's docstring and CLAUDE.md's "Target end
product" for why this is now shared rather than duplicated a third
time). Also shares the Summarizer classes themselves
(BedrockSummarizer/GroqSummarizer) via their generic .chat() method,
so this agent is model-agnostic between Bedrock and Groq exactly like
the compliance agent, via the same LLM_PROVIDER env var.
"""
import os
import re
from types import SimpleNamespace
from typing import List, TypedDict, Union

from langgraph.graph import END, StateGraph

from agent_common import default_llm as _default_llm
from agent_common import get_langfuse_handler as _get_langfuse_handler
from agent_common import log_step as _log
from agent_common import traced_invocation as _traced_invocation
from bedrock_llm import BedrockSummarizer, BedrockUnavailable
from document_parser import DocumentParseError, parse_document
from groq_llm import GroqSummarizer, GroqUnavailable
from openai_llm import OpenAISummarizer, OpenAIUnavailable
from anthropic_llm import AnthropicSummarizer, AnthropicUnavailable
from research_prompts import (
    RESEARCH_SYNTHESIS_SYSTEM_PROMPT,
    TOPIC_EXTRACTION_SYSTEM_PROMPT,
    build_synthesis_message,
    build_topic_extraction_message,
)
from web_search import WebSearcher, WebSearchUnavailable

Chatter = Union[BedrockSummarizer, GroqSummarizer, OpenAISummarizer, AnthropicSummarizer]
ChatterUnavailable = (BedrockUnavailable, GroqUnavailable, OpenAIUnavailable, AnthropicUnavailable)

MAX_TOPICS = 3  # hard cap enforced in code (not just the prompt) — bounds
                # both the LLM's extraction output and the number of
                # billed web-search calls per request.


MAX_QUERY_WORDS = 16 # a search-engine query, not a pasted paragraph
MAX_FALLBACK_KEYWORDS = 5

# Conversational lead-ins stripped (repeatedly, from the front) so "can you
# please research X for me?" searches for "X". Pure code, no LLM.
_LEAD_IN = re.compile(
    r"^(?:please|pls|plz|hey|hi|yo|ok|okay|sorry|only|thx|thanks|thank you|so|and|then|"
    r"(?:can|could|would|will) (?:you|u|ya)|"
    r"i(?:'d| would)? (?:like|want|need)(?: you)?(?: to)?|"
    r"(?:do|run|perform) (?:some|a) (?:web )?(?:research|search)(?: on| about| for)?|"
    r"research|explain|describe|summari[sz]e|look ?up|look into|find out(?: about)?|search(?: the web)? for|"
    r"search|find|google|investigate|tell me(?: more)? about|"
    r"give me (?:an? )?(?:overview|summary) of|"
    r"what (?:is|are|was|were)|who (?:is|are)|"
    r"(?:more )?(?:info|information|details) (?:on|about)|about|on|for|the)\b[\s,.:;!?-]*",
    re.IGNORECASE,
)
# Trailing chat filler: a follow-on instruction clause ("and summarize it
# ...", ", then list ..."), "w/ sources", and sign-offs. Looped, so they stack.
_TRAILING = re.compile(
    r"(?:(?:\s*[,;&]\s*|\s+(?:and|then|also)\s+)(?:(?:and|then|also)\s+)?(?:summari[sz]e|explain|give me|list|compare|write)\b.*"
    r"|[\s,;&-]+(?:and\s+)?(?:w/|with|incl\.?|including)\s+(?:the\s+)?(?:sources?|citations?|links?|references?)\b.*"
    r"|[\s,;&-]+(?:then[\s,]+)?(?:please[\s,]+)?search(?: (?:it|this))?(?: (?:on|in))?(?: the)? (?:web|internet|online)"
    r"|\s+then"
    r"|\s+(?:for me|please|pls|plz|thanks|thank you|thx|stuff|etc\.?|or something|if you can))"
    r"[\s.,?!]*$",
    re.IGNORECASE,
)
_STOPWORDS = frozenset(
    "a an the of for to in on at by with and or is are was were be been what who how why "
    "when where which that this these those it its as from about into over can could would "
    "should do does did me my i you your please".split()
)


def derive_search_query(text: str) -> str:
    """Turn raw chat text into a compact web-search query: collapse
    whitespace, strip conversational lead-ins/trailers and trailing
    punctuation, cap at MAX_QUERY_WORDS words. Never returns empty for
    non-empty input (falls back to the whitespace-collapsed original)."""
    collapsed = " ".join((text or "").split())
    q = collapsed
    # Strip all filler first (front and back, to a fixed point), cap after.
    while True:
        stripped = _TRAILING.sub("", _LEAD_IN.sub("", q, count=1)).strip(" \t\"'")
        if stripped == q:
            break
        q = stripped
    q = q.strip(" .?!,;:\"'")
    return _cap_words(q or collapsed)


def _cap_words(text: str) -> str:
    """Cap at MAX_QUERY_WORDS words, but never cut right before a token
    containing a digit (so "part 11", "21 CFR 1010.230" survive)."""
    words = text.split()
    end = min(len(words), MAX_QUERY_WORDS)
    while end < len(words) and (
        any(c.isdigit() for c in words[end]) or words[end - 1].lower() in {"part", "section", "cfr", "§"}
    ):
        end += 1
    return " ".join(words[:end])


def simplify_query(query: str) -> str:
    """Retry form of a query that found nothing: stopwords dropped, only
    the first MAX_FALLBACK_KEYWORDS keywords kept."""
    words = [w for w in re.findall(r"\w[\w.+#'-]*", query) if w.lower() not in _STOPWORDS]
    return " ".join(words[:MAX_FALLBACK_KEYWORDS])


class ResearchState(TypedDict, total=False):
    query: str
    document_path: str  # "" if none given; can also be a file-like object
    document_text: str
    topics: list
    search_results: dict
    search_queries: dict  # topic -> queries actually sent to the search backend
    answer: str
    trace: List[str]


# --- Node functions --------------------------------------------------------


def route_after_intake(state: ResearchState) -> str:
    return "parse_document" if state.get("document_path") else "extract_topics"


def parse_document_node(state: ResearchState, *, document_parser) -> dict:
    try:
        text = document_parser(state["document_path"])
        trace = _log(state, "ResearchOrchestrator", f"parsed document ({len(text)} chars)")
        return {"document_text": text, "trace": trace}
    except DocumentParseError as exc:
        # Graceful degrade, same spirit as summarizer_node's template
        # fallback: a bad document shouldn't crash the request if there's
        # still a query to work from.
        trace = _log(state, "ResearchOrchestrator", f"document parse failed ({exc}) — continuing with query alone")
        return {"document_text": "", "trace": trace}


def extract_topics_node(state: ResearchState, *, llm: Chatter) -> dict:
    query = state.get("query", "")
    document_text = state.get("document_text", "")

    if document_text:
        user_message = build_topic_extraction_message(query, document_text)
        try:
            raw = llm.chat(TOPIC_EXTRACTION_SYSTEM_PROMPT, user_message)
            topics = [line.strip("- ").strip() for line in raw.splitlines() if line.strip()]
        except ChatterUnavailable:
            # No topics extracted — fall back to the query alone if there
            # is one, otherwise there's nothing left to research.
            topics = [query] if query else []
    else:
        # Query-only: the query itself is the one topic. Skips the
        # extraction LLM call entirely — nothing to extract from.
        topics = [query] if query else []

    topics = [t for t in topics if t][:MAX_TOPICS]
    trace = _log(state, "ResearchPlanner", f"topics={topics}")
    return {"topics": topics, "trace": trace}


def _search_with_fallback(topic: str, web_searcher: WebSearcher, trace: list):
    """One topic: search with the cleaned query; if that raises
    WebSearchUnavailable or finds nothing, retry once with a simplified
    keyword query (skipped when identical). Never raises — after both
    attempts it degrades to [] (the honest "no results" path)."""
    primary = derive_search_query(topic)
    queries = [primary]
    simplified = simplify_query(primary)
    if simplified and simplified.lower() != primary.lower():
        queries.append(simplified)

    sent = []
    for query in queries:
        sent.append(query)
        try:
            found = web_searcher.search(query)
        except WebSearchUnavailable as exc:
            trace.append(f"[ResearchRetriever] web search failed for '{query}': {exc}")
            continue
        trace.append(f"[ResearchRetriever] found {len(found)} results for '{query}'")
        if found:
            return found, sent
    return [], sent


def web_research_node(state: ResearchState, *, web_searcher: WebSearcher) -> dict:
    results = {}
    queries_sent = {}
    trace = list(state.get("trace", []))
    for topic in state.get("topics", []):
        # One topic's search failing shouldn't kill the others.
        results[topic], queries_sent[topic] = _search_with_fallback(topic, web_searcher, trace)
    return {"search_results": results, "search_queries": queries_sent, "trace": trace}


def _template_draft(state: ResearchState) -> str:
    """Non-LLM fallback. Two distinct cases: no topic found any results at
    all (nothing to show but say so), vs. results exist but synthesis
    failed (show the raw results instead of losing them)."""
    document_text = state.get("document_text", "")
    topics = state.get("topics", [])
    search_results = state.get("search_results", {})
    lines = []
    if document_text:
        lines.append(f"Document summary (first 300 chars): {document_text[:300].rstrip()}...")
        lines.append("")

    if not any(search_results.get(t) for t in topics):
        lines.append("No web search results were found for: " + ", ".join(topics) + ".")
        tried = state.get("search_queries", {})
        for topic in topics:
            if tried.get(topic):
                shown = " | ".join(repr(q) for q in tried[topic])
                lines.append(f"Searched as: {shown}. Try rephrasing with specific keywords.")
        return "\n".join(lines)

    lines.append("Raw web search results (unverified; synthesis unavailable):")
    for topic in topics:
        results = search_results.get(topic, [])
        lines.append(f"\n{topic}:")
        if not results:
            lines.append("  (no results)")
            continue
        for r in results:
            lines.append(f"  • {r['title']} ({r['url']}): {r['snippet'][:200].rstrip()}...")
    return "\n".join(lines)


def _with_fallback(draft: str, state: ResearchState, fallback) -> str:
    """#37: when web search found nothing, append the injected fallback's
    text (e.g. a local-KB lookup), clearly labelled. Any fallback failure or
    empty result leaves the plain "Searched as ..." draft unchanged."""
    if fallback is None:
        return draft
    topics = state.get("topics", [])
    query = derive_search_query(topics[0]) if topics else derive_search_query(state.get("query", ""))
    try:
        text = fallback(query)
    except Exception:  # injected boundary: any failure degrades, never raises
        return draft
    if not text or not str(text).strip():
        return draft
    return (
        "Web search found nothing for this request, so the following comes from the local knowledge base "
        "instead (not from web sources):\n\n"
        f"{str(text).strip()}\n\n---\n{draft}"
    )


_TRUNC_MARKER = "\n\n[Note: the end of this report was cut off and has been removed.]"
_DANGLING_LINK = re.compile(r"(?:\[[^\]\n]*\]\([^)\s]*|\[[^\]\n]*|\(https?://[^)\s]*)$")
_SENTENCE_END = re.compile(r"[.!?][\"')\]*]*(?=\s|$)")


def repair_truncated(answer: str) -> str:
    """#50: an answer cut off mid-link (token cap, provider
    quirk) is cut back to the last complete sentence with an explicit note,
    never shown as a dangling "[text](https://..." fragment. A reply that
    already ends cleanly (sentence end, closed link, bare closed URL) is
    returned unchanged."""
    text = (answer or "").rstrip()
    if not text:
        return answer
    m = _DANGLING_LINK.search(text)
    if m and m.group(0).startswith(("[", "(")):
        head = text[: m.start()].rstrip()  # open link/paren at the very end
    else:
        return answer  # no dangling link/paren: leave the text as written
    ends = list(_SENTENCE_END.finditer(head))
    if ends:
        head = head[: ends[-1].end()]
    return head.rstrip() + _TRUNC_MARKER


def _scope_note(state: ResearchState) -> str:
    """#50: qualifiers in the request ("... for banks") that no retrieved
    title/snippet mentions. Computed in code from the search results, so the
    report can't silently answer a broader question than the one asked."""
    topics = state.get("topics", [])
    results = state.get("search_results", {})
    corpus = " ".join(
        f"{r.get('title', '')} {r.get('snippet', '')}" for t in topics for r in results.get(t, [])
    ).lower()
    missing = []
    for topic in topics:
        # Only the qualifier after the last "for/in/at/among/within/by"
        # ("GDPR fines FOR BANKS"): precise, unlike checking every keyword
        # against short snippets.
        # #126: only the first clause: the planner's ", and synthesize a report
        # with sources" tail is an instruction to the agent, not a topic.
        first_clause = derive_search_query(topic).split(",")[0]
        parts = re.split(r"\b(?:for|in|at|among|within|by|affecting)\b", first_clause, flags=re.I)
        qualifier = parts[-1] if len(parts) > 1 else ""
        for w in re.findall(r"[A-Za-z][\w'-]*", qualifier):
            lw = w.lower()
            if len(lw) < 4 or lw in _STOPWORDS or lw in _SCOPE_IGNORE or lw[:5] in _SCOPE_IGNORE_STEMS or lw in (m.lower() for m in missing):
                continue
            if lw[:5] not in corpus:  # crude stem: "banks" ~ "bank", "banking"
                missing.append(w)
    if not missing:
        return ""
    return (
        "\n\nCoverage note: none of the retrieved sources mention "
        + ", ".join(f"'{w}'" for w in missing[:4])
        + ", so this report may not address that part of your request."
    )


_NUMBER = re.compile(r"\d[\d,]*(?:\.\d+)?")


def _numbers(text: str) -> set:
    return {m.rstrip(",").replace(",", "") for m in _NUMBER.findall(text or "")}


def _unsourced_note(answer: str, state: ResearchState) -> str:
    """#68: figures in the report (fine amounts, article/section numbers, day
    counts) that appear in no retrieved title, snippet or URL and not in the
    user's own message. Computed in code from the search results, so a number
    the model added from its own memory is always flagged, with or without a
    disclaimer of its own. Covers the report body only (not the closing note)."""
    results = state.get("search_results", {})
    corpus = " ".join(
        f"{r.get('title', '')} {r.get('snippet', '')} {r.get('url', '')}"
        for rs in results.values() for r in rs
    )
    known = _numbers(corpus) | _numbers(state.get("query", "")) | _numbers(" ".join(state.get("topics", [])))
    known |= _numbers(state.get("document_text", ""))
    body = re.sub(r"(?m)^\s*\d+[.)]\s+", "", answer or "")  # "1. " list markers are not figures
    # One-digit numbers ("5 results", "3 sources") and zero-padded date parts
    # ("01") are the report's own counting, not sourced facts, so they are skipped.
    extra = sorted(
        (n for n in _numbers(body) - known if len(n) > 1 and not n.startswith("0")), key=lambda n: (len(n), n)
    )
    if not extra:
        return ""
    return (
        "\n\nSource check: the number(s) " + ", ".join(extra[:8])
        + " in this report do not appear in any retrieved source, so treat them as unsourced, "
        "not as findings from the search."
    )


_SCOPE_IGNORE = frozenset(
    "only then sorry search web online internet google summary overview latest current "
    "please tell give list find show some also just really actually".split()
)


# #126: time words ("this year", "past few months"), reporting/instruction
# words the planner adds ("announced", "report", "synthesize") are never a
# subject the sources must mention. Matched on the first 5 letters, like the
# source check, so "reported"/"reports" and "months"/"monthly" are one entry.
_SCOPE_IGNORE_STEMS = frozenset(
    "year month week quart today tonig yeste recen lates lately past few last next ago since "
    "days decad repor announ summa synth searc citin cited sourc websi onlin "
    "quick brief news updat overv said says".split()
)


SYNTHESIS_MEDIUM_MODELS = ("claude-haiku-5-5",)


def synthesis_reasoning_effort(model_id=None):
    """off|low|medium|high for the Research SYNTHESIS call, from
    RESEARCH_REASONING_EFFORT. "default" or unrecognised = leave the llm alone
    (None). Unset: "medium" for Haiku 5.5 only. Why: with no thinking parameter
    the request keeps max_tokens=1200, thinking tokens count against it, and
    the long synthesis hit the cap and fell back to the raw template in the
    Orchestrator end-to-end check. An explicit effort makes AnthropicSummarizer
    raise max_tokens to REASONING_MAX_TOKENS (4096), so medium thinking plus
    the report fits."""
    raw = os.environ.get("RESEARCH_REASONING_EFFORT", "").strip().lower()
    if raw in ("off", "low", "medium", "high"):
        return raw
    if raw:
        return None
    return "medium" if model_id in SYNTHESIS_MEDIUM_MODELS else None


def _synthesis_llm(llm):
    """The llm the synthesize node uses: for an AnthropicSummarizer needing a
    different level, a private copy (the shared one is never mutated, so topic
    extraction keeps its request) sharing the original's usage_totals. Anything
    else is returned unchanged."""
    effort = synthesis_reasoning_effort(getattr(llm, "model_id", None))
    if effort and isinstance(llm, AnthropicSummarizer) and llm.reasoning_effort != effort:
        copy = AnthropicSummarizer(model_id=llm.model_id, api_key=llm.api_key, reasoning_effort=effort)
        copy.usage_totals = llm.usage_totals
        return copy
    return llm


# GitHub #118: some models (gpt-oss) emit chat-UI citation markers like "【4†source】" or "【4†L1-L5】". They point at
# nothing the reader can open, so they are removed in code.
_CITATION_MARKER = re.compile(r"\s*【[^【】]*†[^【】]*】")


def strip_citation_markers(text: str) -> str:
    return _CITATION_MARKER.sub("", text) if text else text


def synthesize_node(state: ResearchState, *, llm: Chatter, fallback=None) -> dict:
    topics = state.get("topics", [])
    search_results = state.get("search_results", {})

    if not any(search_results.get(t) for t in topics):
        # Nothing to ground a synthesis in — don't let the model guess
        # with no sources, same principle as verifier_node's
        # grounded/escalate split in the compliance agent.
        answer = _with_fallback(_template_draft(state), state, fallback)
        trace = _log(state, "ResearchSummarizer", "no web results for any topic — using template fallback")
        return {"answer": answer, "trace": trace}

    user_message = build_synthesis_message(state.get("document_text", ""), topics, search_results)
    try:
        answer = llm.chat(RESEARCH_SYNTHESIS_SYSTEM_PROMPT, user_message)
        answer = strip_citation_markers(repair_truncated(answer))
        answer = answer + _unsourced_note(answer, state) + _scope_note(state)
        trace = _log(state, "ResearchSummarizer", f"generated via {llm.model_id}")
    except ChatterUnavailable as exc:
        answer = _template_draft(state)
        trace = _log(state, "ResearchSummarizer", f"LLM unavailable ({exc}); using template fallback")
    return {"answer": answer, "trace": trace}


class ResearchAgentGraph:
    def __init__(self, llm: Chatter = None, web_searcher: WebSearcher = None, document_parser=None, fallback=None):
        self.llm = llm or _default_llm()
        self.synthesis_llm = _synthesis_llm(self.llm)
        self.web_searcher = web_searcher or WebSearcher()
        self.document_parser = document_parser or parse_document
        # Optional `fallback(query) -> str | None`, used only when web search
        # found nothing for every topic. None = unchanged behaviour.
        self.fallback = fallback
        self.langfuse_handler = _get_langfuse_handler()
        self.app = self._build_graph()

    def _build_graph(self):
        graph = StateGraph(ResearchState)
        graph.add_node("intake", lambda s: {})
        graph.add_node("parse_document", lambda s: parse_document_node(s, document_parser=self.document_parser))
        graph.add_node("extract_topics", lambda s: extract_topics_node(s, llm=self.llm))
        graph.add_node("web_research", lambda s: web_research_node(s, web_searcher=self.web_searcher))
        graph.add_node("synthesize", lambda s: synthesize_node(s, llm=self.synthesis_llm, fallback=self.fallback))

        graph.set_entry_point("intake")
        graph.add_conditional_edges(
            "intake", route_after_intake,
            {"parse_document": "parse_document", "extract_topics": "extract_topics"},
        )
        graph.add_edge("parse_document", "extract_topics")
        graph.add_edge("extract_topics", "web_research")
        graph.add_edge("web_research", "synthesize")
        graph.add_edge("synthesize", END)
        return graph.compile()

    def handle(self, query: str = "", document_path=None) -> SimpleNamespace:
        if not query and not document_path:
            raise ValueError("ResearchAgentGraph.handle() needs a query, a document, or both")
        with _traced_invocation(
            self.langfuse_handler,
            "ResearchAgentGraph",
            ["research"],
            {"query": query, "document_path": document_path or ""},
        ) as (config, set_answer):
            final_state = self.app.invoke(
                {"query": query, "document_path": document_path or "", "trace": []}, config=config
            )
            set_answer(final_state.get("answer"))
        return SimpleNamespace(**final_state)


if __name__ == "__main__":
    agent = ResearchAgentGraph()
    result = agent.handle(query="Kubernetes")
    print("\n".join(result.trace))
    print("\n--- ANSWER ---\n")
    print(result.answer)
