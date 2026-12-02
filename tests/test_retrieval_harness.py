"""Offline tests for eval/retrieval_harness.py (issues #14/#15): no AWS calls."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "eval"))

import retrieval_harness as h  # noqa: E402
from retriever import Chunk, Retriever  # noqa: E402


class FakeEmbedder:
    def __init__(self, vec):
        self.vec = np.asarray(vec, dtype=np.float32)

    def embed_query(self, text):
        return self.vec


def _unit(*v):
    v = np.asarray(v, dtype=np.float32)
    return v / np.linalg.norm(v)


def _retriever(query_vec=(1, 1, 0)):
    # section A: one chunk, best single match; section B: four chunks, each a bit lower
    chunks = [
        Chunk("A#0", "A", "A", "alpha single chunk"),
        Chunk("B#0", "B", "B", "opening applicability clause"),
        Chunk("B#1", "B", "B", "middle filler text"),
        Chunk("B#2", "B", "B", "subpoena satisfactory assurance paragraph"),
        Chunk("B#3", "B", "B", "tail filler"),
    ]
    matrix = np.stack(
        [_unit(1, 1.0, 0), _unit(1, 2.0, 0), _unit(1, 1.3, 0), _unit(1, 1.25, 0), _unit(1, 1.2, 0)]
    )
    return Retriever(chunks, matrix, FakeEmbedder(_unit(*query_vec)))


def test_variant_defaults_keep_section_ranking_and_legacy_evidence():
    base = _retriever()
    var = h.VariantRetriever(base)
    a = base.search("q", top_k=2)
    b = var.search("q", top_k=2)
    assert [x["source_id"] for x in a] == [x["source_id"] for x in b]
    # legacy evidence = best chunk +/- 1 neighbour + leading chunk
    b_hit = [x for x in b if x["source_id"] == "B"][0]
    assert "tail filler" in b_hit["text"] and "opening applicability clause" in b_hit["text"]


def test_section_aggregation_can_promote_multi_chunk_section():
    base = _retriever()
    assert base.search("q", top_k=1)[0]["source_id"] == "A"
    # B has three near-top chunks; A's lone chunk gets padded slots, so B wins at alpha=1
    promoted = h.VariantRetriever(base, agg_alpha=1.0).search("q", top_k=1)
    assert promoted[0]["source_id"] == "B"
    # returned score is still the raw cosine of the best chunk
    assert promoted[0]["score"] == pytest.approx(float(base.matrix[4] @ _unit(1, 1, 0)))


def test_hybrid_evidence_includes_lexical_match_and_leading_chunk():
    base = _retriever()
    var = h.VariantRetriever(base, legacy=False)
    hit = [x for x in var.search("subpoena satisfactory assurance", top_k=2) if x["source_id"] == "B"][0]
    assert "satisfactory assurance" in hit["text"]
    assert "opening applicability clause" in hit["text"]  # leading chunk always kept


def test_cached_embedder_roundtrip_and_miss(tmp_path):
    path = tmp_path / "c.npz"
    emb = h.CachedEmbedder(path)
    with pytest.raises(RuntimeError):
        emb.embed_query("not cached")
    emb.vecs["hello"] = np.ones(4, dtype=np.float32)
    emb.dirty = True
    emb.save()
    again = h.CachedEmbedder(path)
    assert again.embed_query("hello").tolist() == [1, 1, 1, 1]


def test_score_item_s_p_and_regress():
    hits = [
        {"source_id": "S1", "text": "foo satisfactory assurance bar"},
        {"source_id": "S2", "text": "x"},
        {"source_id": "S3", "text": "y"},
    ]
    s = h.score_item("dev_s", {"gold": ["S1", "S2", "S9"]}, hits)
    assert s["recall"] == pytest.approx(2 / 3) and not s["full"] and s["any"]
    p = h.score_item("heldout_p", {"section": "S1", "phrases": ["Satisfactory Assurance"]}, hits)
    assert p["section"] and p["evidence"]
    p2 = h.score_item("heldout_p", {"section": "S2", "phrases": ["satisfactory assurance"]}, hits)
    assert p2["section"] and not p2["evidence"]
    r = h.score_item("regress", {"gold": ["S3"], "phrases": ["nope"]}, hits)
    assert r["any"] and not r["evidence"]


def test_validate_phrases_flags_bad_gold(tmp_path):
    kb = tmp_path / "kb.json"
    kb.write_text(json.dumps([{"id": "X 1", "title": "t", "part": "p", "text": "The quick brown fox"}]))
    good = {"dev_p": [{"q": "q", "section": "X 1", "phrases": ["quick brown"]}]}
    bad = {"dev_p": [{"q": "q", "section": "X 1", "phrases": ["lazy dog"]}, {"q": "q2", "gold": ["Y 2"]}]}
    assert h.validate_phrases(good, kb) == []
    assert len(h.validate_phrases(bad, kb)) == 2


def test_shipped_query_sets_are_valid():
    qs = h.load_queries()
    assert set(qs) == set(h.SET_NAMES)
    assert h.validate_phrases(qs) == []


def test_evaluate_skips_uncached_queries_for_all_variants():
    class Boom(FakeEmbedder):
        def embed_query(self, text):
            if "uncached" in text:
                raise RuntimeError(f"query embedding not cached: {text!r}")
            return super().embed_query(text)

    base = _retriever()
    base.embedder = Boom((1, 1, 0))

    class Clf:
        def predict(self, q):
            return {"intent": "x", "description": "d", "confidence": 0.1, "has_signal": False}

    items = [{"q": "fine", "gold": ["A"]}, {"q": "uncached one", "gold": ["A"]}]
    kept, rows = h._scored(base, "dev_x", items, ["baseline", "shipped"], Clf())
    assert [i["q"] for i in kept] == ["fine"]
    assert len(rows["baseline"]) == len(rows["shipped"]) == 1


def test_remainder_query_sets_are_valid_and_nonoverlapping():
    path = Path(h.__file__).resolve().parent / "retrieval_remainder_queries.json"
    sets = h.load_queries(path)
    assert {"dev_fda", "dev_hipaa_le", "hold_fda", "hold_hipaa_le", "hold_ctrl"} <= set(sets)
    assert h.validate_phrases(sets) == []  # every gold section exists in the KB
    dev = {it["q"] for k, v in sets.items() if k.startswith("dev_") for it in v}
    held = {it["q"] for k, v in sets.items() if k.startswith("hold_") for it in v}
    assert not dev & held
