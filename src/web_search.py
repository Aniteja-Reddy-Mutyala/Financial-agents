"""Free, no-API-key web search for the Research agent (src/research_agent.py),
via the `ddgs` package (the current PyPI name for the renamed
`duckduckgo_search` — see .claude/skills/edit-research-agent/SKILL.md for
why this was picked over a paid search API). Same lazy-client + typed-
exception pattern as BedrockSummarizer/GroqSummarizer/BedrockEmbedder.

ddgs stays the only path for anyone who hasn't opted in. When ddgs raises
WebSearchUnavailable, or returns no results, and the opt-in is set
(TAVILY_API_KEY plus WEB_SEARCH_FALLBACK=tavily — same "explicit env var
pair" convention as LLM_PROVIDER/SUBAGENT_PROVIDER/SAFETY_CLASSIFIER, since
Tavily is a paid API), WebSearcher.search() tries Tavily once before
degrading further. Tavily's own failure is caught the same way (one
external boundary -> one typed exception -> one fallback) and never
escapes search(): it degrades to ddgs's original outcome (its error, or
an empty list), exactly as if the opt-in were unset.
"""
import os

from retry_utils import log_retry, retry_with_backoff


class WebSearchUnavailable(Exception):
    pass


class TavilySearchUnavailable(Exception):
    pass


def _tavily_fallback_enabled():
    return bool(os.environ.get("TAVILY_API_KEY")) and (
        os.environ.get("WEB_SEARCH_FALLBACK", "").strip().lower() == "tavily"
    )


class TavilySearcher:
    """Thin facade over tavily-python's TavilyClient — the paid fallback
    used only when _tavily_fallback_enabled(). Needs the `tavily-python`
    package (`pip install tavily-python` — not in requirements.txt, opt-in
    like `groq`) and TAVILY_API_KEY (see .env.example)."""

    def __init__(self, max_results=5):
        self.max_results = max_results
        self._client = None

    @property
    def client(self):
        if self._client is None:
            from tavily import TavilyClient  # lazy import, opt-in dependency

            self._client = TavilyClient(api_key=os.environ["TAVILY_API_KEY"])
        return self._client

    def search(self, query, max_results=None):
        """Returns [{"title", "url", "snippet"}, ...]. Raises
        TavilySearchUnavailable on any client failure — never escapes to
        callers outside this module (see WebSearcher.search)."""
        try:
            client = self.client
            raw = retry_with_backoff(
                lambda: client.search(query, max_results=max_results or self.max_results),
                on_retry=log_retry("TavilySearcher.search"),
            )
        except Exception as exc:
            raise TavilySearchUnavailable(str(exc)) from exc
        results = raw.get("results", []) if isinstance(raw, dict) else raw
        return [
            {"title": r.get("title", ""), "url": r.get("url", ""), "snippet": r.get("content", "")}
            for r in results
        ]


class WebSearcher:
    """Thin facade over ddgs.DDGS, with an opt-in Tavily fallback."""

    def __init__(self, max_results=5):
        self.max_results = max_results
        self._client = None
        self._tavily_searcher = None

    @property
    def client(self):
        if self._client is None:
            from ddgs import DDGS  # lazy import

            self._client = DDGS()
        return self._client

    @property
    def tavily(self):
        if self._tavily_searcher is None:
            self._tavily_searcher = TavilySearcher(max_results=self.max_results)
        return self._tavily_searcher

    def search(self, query, max_results=None):
        """Returns [{"title", "url", "snippet"}, ...]. Empty/whitespace
        query short-circuits to [] without calling the client, same
        convention as Retriever.search(). Raises WebSearchUnavailable only
        if ddgs fails AND the Tavily fallback is unset/also fails."""
        if not query or not query.strip():
            return []
        client = self.client
        try:
            raw = retry_with_backoff(
                lambda: client.text(query, max_results=max_results or self.max_results),
                on_retry=log_retry("WebSearcher.search"),
            )
        except Exception as exc:
            return self._tavily_fallback(query, max_results, WebSearchUnavailable(str(exc)))
        results = [
            {"title": r.get("title", ""), "url": r.get("href", ""), "snippet": r.get("body", "")}
            for r in raw
        ]
        return results if results else self._tavily_fallback(query, max_results, None)

    def _tavily_fallback(self, query, max_results, ddgs_error):
        """Called once ddgs itself is out of the picture — either it
        raised (ddgs_error set) or it returned no results (ddgs_error
        None). Tries Tavily only when opted in; Tavily failing degrades to
        ddgs's own outcome (re-raise ddgs_error, or return [])."""
        if _tavily_fallback_enabled():
            try:
                results = self.tavily.search(query, max_results=max_results)
            except TavilySearchUnavailable:
                results = []
            if results:
                return results
        if ddgs_error is not None:
            raise ddgs_error
        return []


class ReplayWebSearcher(WebSearcher):
    """Opt-in deterministic stand-in for WebSearcher: serves previously
    recorded ddgs results from a JSON fixture {query: [result, ...]} (same
    {"title","url","snippet"} shape search() returns), with no network.
    A query with no recorded fixture raises WebSearchUnavailable, so the
    Research agent's normal failure path is exercised instead of a silent
    empty result. Used by eval/run_e2e_eval.py when WEB_SEARCH_REPLAY is
    set (path to a fixture file)."""

    def __init__(self, fixtures, max_results=5):
        super().__init__(max_results=max_results)
        self.fixtures = fixtures

    @classmethod
    def from_file(cls, path, **kwargs):
        import json

        with open(path, encoding="utf-8") as fh:
            return cls(json.load(fh), **kwargs)

    def search(self, query, max_results=None):
        if not query or not query.strip():
            return []
        if query not in self.fixtures:
            raise WebSearchUnavailable(f"no recorded ddgs fixture for query: {query!r}")
        return [dict(r) for r in self.fixtures[query][: max_results or self.max_results]]


if __name__ == "__main__":
    searcher = WebSearcher()
    for result in searcher.search("Python programming language", max_results=2):
        print(result["title"], "-", result["url"])
