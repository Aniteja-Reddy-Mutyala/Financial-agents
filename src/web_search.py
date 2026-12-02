"""Free, no-API-key web search for the Research agent (src/research_agent.py),
via the `ddgs` package (the current PyPI name for the renamed
`duckduckgo_search` — see .claude/skills/edit-research-agent/SKILL.md for
why this was picked over a paid search API). Same lazy-client + typed-
exception pattern as BedrockSummarizer/GroqSummarizer/BedrockEmbedder.
"""
from retry_utils import log_retry, retry_with_backoff


class WebSearchUnavailable(Exception):
    pass


class WebSearcher:
    """Thin facade over ddgs.DDGS."""

    def __init__(self, max_results=5):
        self.max_results = max_results
        self._client = None

    @property
    def client(self):
        if self._client is None:
            from ddgs import DDGS  # lazy import

            self._client = DDGS()
        return self._client

    def search(self, query, max_results=None):
        """Returns [{"title", "url", "snippet"}, ...]. Empty/whitespace
        query short-circuits to [] without calling the client, same
        convention as Retriever.search(). Raises WebSearchUnavailable on
        any client failure."""
        if not query or not query.strip():
            return []
        client = self.client
        try:
            raw = retry_with_backoff(
                lambda: client.text(query, max_results=max_results or self.max_results),
                on_retry=log_retry("WebSearcher.search"),
            )
        except Exception as exc:
            raise WebSearchUnavailable(str(exc)) from exc
        return [
            {"title": r.get("title", ""), "url": r.get("href", ""), "snippet": r.get("body", "")}
            for r in raw
        ]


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
