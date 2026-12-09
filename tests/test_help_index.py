"""Help corpus + help index machinery (src/help_index.py): free, fake embedder,
tmp_path caches. Also guards that the regulatory retriever/index is untouched.
Real relevance (does 'how do I book a meeting' rank calendar first) needs real
Titan embeddings and was measured live once, not here."""
import hashlib
import json

import numpy as np
import pytest

import help_index
import retriever
from bedrock_embeddings import BedrockEmbeddingUnavailable
from help_index import HELP_DIR, HelpIndex, HelpIndexUnavailable, build_help_index, load_help_chunks
from planner_agent import DEFAULT_AVAILABLE_AGENTS


class _KeywordEmbedder:
    """3-dim fake: axis 0 'case', axis 1 'email', axis 2 other. Records queries."""

    def __init__(self):
        self.queries = []

    def embed_query(self, text):
        self.queries.append(text)
        t = text.lower()
        v = [float("case" in t), float("email" in t), 0.1]
        n = sum(x * x for x in v) ** 0.5
        return [x / n for x in v]


class _DownEmbedder:
    def embed_query(self, text):
        raise BedrockEmbeddingUnavailable("down")


def _docs(tmp_path):
    d = tmp_path / "help"
    d.mkdir()
    (d / "case.md").write_text("# Case agent\n\nOpen a case with a title.")
    (d / "email.md").write_text("# Email agent\n\nSend an email to a person.")
    return d


def _built(tmp_path, embedder=None):
    d = _docs(tmp_path)
    emb, meta = tmp_path / "h.npz", tmp_path / "h.json"
    build_help_index(embedder or _KeywordEmbedder(), d, emb, meta)
    return d, emb, meta


# --- the real corpus ---


def test_every_agent_has_a_doc_plus_an_overview():
    stems = {p.stem for p in HELP_DIR.glob("*.md")}
    assert stems == (set(DEFAULT_AVAILABLE_AGENTS) - {"help"}) | {"overview"}


def test_docs_are_short_and_state_their_limits():
    for c in load_help_chunks():
        words = len(c.text.split())
        assert 100 <= words <= 320, (c.source_id, words)
        assert "Example requests" in c.text or "Limits" in c.text, c.source_id
    for stem in ("calendar", "email", "case", "notification", "document"):
        text = next(c.text for c in load_help_chunks() if c.source_id == stem)
        assert "local simulation" in text, stem


def test_load_chunks_title_source_and_embed_text(tmp_path):
    chunks = load_help_chunks(_docs(tmp_path))
    assert [c.source_id for c in chunks] == ["case", "email"]
    assert chunks[0].title == "Case agent" and chunks[0].text == "Open a case with a title."
    assert chunks[0].embed_text.startswith("Case agent")


# --- build + search ---


def test_build_and_search_ranks_the_right_doc_first(tmp_path):
    d, emb, meta = _built(tmp_path)
    idx = HelpIndex(_KeywordEmbedder(), d, emb, meta)
    hits = idx.search("how do I add a case", top_k=2)
    assert [h["source_id"] for h in hits] == ["case", "email"]
    assert hits[0]["score"] > hits[1]["score"]
    assert set(hits[0]) == {"source_id", "title", "text", "score"}
    assert idx.search("send an email", top_k=1)[0]["source_id"] == "email"


def test_blank_query_and_zero_top_k_never_embed(tmp_path):
    d, emb, meta = _built(tmp_path)
    fake = _KeywordEmbedder()
    idx = HelpIndex(fake, d, emb, meta)
    assert idx.search("   ") == [] and idx.search("") == [] and idx.search("case", top_k=0) == []
    assert fake.queries == []


def test_construction_reads_nothing(tmp_path):
    HelpIndex(_KeywordEmbedder(), tmp_path / "nope", tmp_path / "x.npz", tmp_path / "x.json")  # no raise


def test_missing_index_files_raise_typed(tmp_path):
    idx = HelpIndex(_KeywordEmbedder(), _docs(tmp_path), tmp_path / "x.npz", tmp_path / "x.json")
    with pytest.raises(HelpIndexUnavailable):
        idx.search("case")


def test_corrupt_meta_raises_typed(tmp_path):
    d, emb, meta = _built(tmp_path)
    meta.write_text("{not json")
    with pytest.raises(HelpIndexUnavailable):
        HelpIndex(_KeywordEmbedder(), d, emb, meta).search("case")


def test_size_mismatch_raises_typed(tmp_path):
    d, emb, meta = _built(tmp_path)
    meta.write_text(json.dumps(json.loads(meta.read_text())[:1]))
    with pytest.raises(HelpIndexUnavailable, match="inconsistent"):
        HelpIndex(_KeywordEmbedder(), d, emb, meta).search("case")


def test_stale_index_after_doc_edit_raises_typed(tmp_path):
    d, emb, meta = _built(tmp_path)
    (d / "case.md").write_text("# Case agent\n\nChanged text.")
    with pytest.raises(HelpIndexUnavailable, match="changed"):
        HelpIndex(_KeywordEmbedder(), d, emb, meta).search("case")


def test_embedder_outage_raises_typed(tmp_path):
    d, emb, meta = _built(tmp_path)
    with pytest.raises(HelpIndexUnavailable, match="embedding failed"):
        HelpIndex(_DownEmbedder(), d, emb, meta).search("case")


def test_dimension_mismatch_raises_typed(tmp_path):
    d, emb, meta = _built(tmp_path)

    class _Wide:
        def embed_query(self, t):
            return [1.0] * 7

    with pytest.raises(HelpIndexUnavailable, match="dimension"):
        HelpIndex(_Wide(), d, emb, meta).search("case")


def test_build_with_no_docs_raises_typed(tmp_path):
    (tmp_path / "empty").mkdir()
    with pytest.raises(HelpIndexUnavailable):
        build_help_index(_KeywordEmbedder(), tmp_path / "empty", tmp_path / "a.npz", tmp_path / "a.json")


# --- the regulatory index is untouched ---


def test_help_paths_are_separate_from_the_regulatory_index():
    assert help_index.HELP_EMBEDDINGS_PATH != retriever.EMBEDDINGS_PATH
    assert help_index.HELP_META_PATH != retriever.META_PATH
    assert help_index.HELP_DIR != retriever.KB_PATH.parent
    assert not any(p.name == "kb.json" for p in HELP_DIR.iterdir())


def test_building_a_help_index_writes_only_its_own_files(tmp_path):
    tracked = [retriever.KB_PATH, retriever.EMBEDDINGS_PATH, retriever.META_PATH]
    before = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in tracked if p.exists()}
    mtimes = {p: p.stat().st_mtime_ns for p in before}
    _built(tmp_path)
    for p, digest in before.items():
        assert hashlib.sha256(p.read_bytes()).hexdigest() == digest
        assert p.stat().st_mtime_ns == mtimes[p]


def test_regulatory_chunk_loading_ignores_help_docs():
    ids = {c.source_id for c in retriever.load_chunks()}
    assert ids.isdisjoint({"overview", "case", "email", "calendar", "document", "notification", "research", "compliance"})


def test_checked_in_help_index_matches_the_docs():
    """The shipped cache must describe exactly the current docs (stale-cache guard);
    if this fails, run python3 src/help_index.py (real, billed, ~8 Titan calls)."""
    meta = json.loads(help_index.HELP_META_PATH.read_text())
    assert {m["chunk_id"]: m["text"] for m in meta} == {c.chunk_id: c.text for c in load_help_chunks()}
    assert np.load(help_index.HELP_EMBEDDINGS_PATH)["matrix"].shape[0] == len(meta)
