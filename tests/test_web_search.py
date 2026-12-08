"""Tests for WebSearcher — mocked, no real ddgs network calls."""
import pytest

from web_search import TavilySearcher, TavilySearchUnavailable, WebSearcher, WebSearchUnavailable


class _FakeDDGSClient:
    def __init__(self, results=None, exc=None):
        self.results = results if results is not None else []
        self.exc = exc
        self.received_kwargs = None

    def text(self, query, **kwargs):
        self.received_kwargs = {"query": query, **kwargs}
        if self.exc is not None:
            raise self.exc
        return self.results


class _FakeTavilyClient:
    def __init__(self, results=None, exc=None):
        self.results = results if results is not None else []
        self.exc = exc
        self.received_kwargs = None

    def search(self, query, **kwargs):
        self.received_kwargs = {"query": query, **kwargs}
        if self.exc is not None:
            raise self.exc
        return {"results": self.results}


def _searcher_with_fake_client(fake_client):
    s = WebSearcher()
    s._client = fake_client  # bypass lazy DDGS() construction
    return s


def _enable_tavily_fallback(monkeypatch):
    monkeypatch.setenv("TAVILY_API_KEY", "fake-tavily-key")
    monkeypatch.setenv("WEB_SEARCH_FALLBACK", "tavily")


def _searcher_with_fake_tavily(fake_ddgs_client, fake_tavily_client):
    s = _searcher_with_fake_client(fake_ddgs_client)
    s._tavily_searcher = TavilySearcher()
    s._tavily_searcher._client = fake_tavily_client  # bypass lazy TavilyClient() construction
    return s


def test_clear_cut_search_shapes_results():
    fake = _FakeDDGSClient(results=[
        {"title": "Kubernetes docs", "href": "https://kubernetes.io/docs", "body": "What is Kubernetes"},
    ])
    searcher = _searcher_with_fake_client(fake)
    results = searcher.search("Kubernetes")
    assert results == [
        {"title": "Kubernetes docs", "url": "https://kubernetes.io/docs", "snippet": "What is Kubernetes"}
    ]


def test_clear_cut_passes_max_results():
    fake = _FakeDDGSClient(results=[])
    searcher = _searcher_with_fake_client(fake)
    searcher.search("Kubernetes", max_results=7)
    assert fake.received_kwargs["max_results"] == 7


def test_edge_empty_query_short_circuits_without_calling_client():
    fake = _FakeDDGSClient(results=[{"title": "x", "href": "y", "body": "z"}])
    searcher = _searcher_with_fake_client(fake)
    assert searcher.search("") == []
    assert searcher.search("   ") == []
    assert fake.received_kwargs is None


def test_edge_client_failure_raises_web_search_unavailable():
    fake = _FakeDDGSClient(exc=RuntimeError("simulated DDGS rate limit"))
    searcher = _searcher_with_fake_client(fake)
    with pytest.raises(WebSearchUnavailable):
        searcher.search("Kubernetes")


def test_edge_missing_fields_default_to_empty_strings():
    fake = _FakeDDGSClient(results=[{}])
    searcher = _searcher_with_fake_client(fake)
    assert searcher.search("Kubernetes") == [{"title": "", "url": "", "snippet": ""}]


def test_clear_cut_tavily_fallback_used_when_ddgs_fails_and_opted_in(monkeypatch):
    _enable_tavily_fallback(monkeypatch)
    fake_ddgs = _FakeDDGSClient(exc=RuntimeError("simulated DDGS rate limit"))
    fake_tavily = _FakeTavilyClient(results=[
        {"title": "Kubernetes docs", "url": "https://kubernetes.io/docs", "content": "What is Kubernetes"},
    ])
    searcher = _searcher_with_fake_tavily(fake_ddgs, fake_tavily)
    results = searcher.search("Kubernetes")
    assert results == [
        {"title": "Kubernetes docs", "url": "https://kubernetes.io/docs", "snippet": "What is Kubernetes"}
    ]
    assert fake_tavily.received_kwargs["query"] == "Kubernetes"


def test_clear_cut_tavily_fallback_used_when_ddgs_returns_no_results(monkeypatch):
    _enable_tavily_fallback(monkeypatch)
    fake_ddgs = _FakeDDGSClient(results=[])
    fake_tavily = _FakeTavilyClient(results=[
        {"title": "Kubernetes docs", "url": "https://kubernetes.io/docs", "content": "What is Kubernetes"},
    ])
    searcher = _searcher_with_fake_tavily(fake_ddgs, fake_tavily)
    results = searcher.search("Kubernetes")
    assert len(results) == 1


def test_edge_both_ddgs_and_tavily_fail_still_degrades_to_web_search_unavailable(monkeypatch):
    _enable_tavily_fallback(monkeypatch)
    fake_ddgs = _FakeDDGSClient(exc=RuntimeError("simulated DDGS rate limit"))
    fake_tavily = _FakeTavilyClient(exc=RuntimeError("simulated Tavily outage"))
    searcher = _searcher_with_fake_tavily(fake_ddgs, fake_tavily)
    with pytest.raises(WebSearchUnavailable):
        searcher.search("Kubernetes")


def test_edge_tavily_fails_but_ddgs_had_no_results_degrades_to_empty_list(monkeypatch):
    _enable_tavily_fallback(monkeypatch)
    fake_ddgs = _FakeDDGSClient(results=[])
    fake_tavily = _FakeTavilyClient(exc=RuntimeError("simulated Tavily outage"))
    searcher = _searcher_with_fake_tavily(fake_ddgs, fake_tavily)
    assert searcher.search("Kubernetes") == []


def test_edge_opt_in_unset_ddgs_failure_raises_without_calling_tavily(monkeypatch):
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    monkeypatch.delenv("WEB_SEARCH_FALLBACK", raising=False)
    fake_ddgs = _FakeDDGSClient(exc=RuntimeError("simulated DDGS rate limit"))
    fake_tavily = _FakeTavilyClient(results=[{"title": "x", "url": "y", "content": "z"}])
    searcher = _searcher_with_fake_tavily(fake_ddgs, fake_tavily)
    with pytest.raises(WebSearchUnavailable):
        searcher.search("Kubernetes")
    assert fake_tavily.received_kwargs is None


def test_edge_opt_in_requires_both_key_and_flag(monkeypatch):
    monkeypatch.setenv("TAVILY_API_KEY", "fake-tavily-key")
    monkeypatch.delenv("WEB_SEARCH_FALLBACK", raising=False)
    fake_ddgs = _FakeDDGSClient(exc=RuntimeError("simulated DDGS rate limit"))
    fake_tavily = _FakeTavilyClient(results=[{"title": "x", "url": "y", "content": "z"}])
    searcher = _searcher_with_fake_tavily(fake_ddgs, fake_tavily)
    with pytest.raises(WebSearchUnavailable):
        searcher.search("Kubernetes")
    assert fake_tavily.received_kwargs is None


def test_edge_tavily_client_failure_raises_tavily_search_unavailable():
    fake = _FakeTavilyClient(exc=RuntimeError("simulated Tavily rate limit"))
    searcher = TavilySearcher()
    searcher._client = fake
    with pytest.raises(TavilySearchUnavailable):
        searcher.search("Kubernetes")
