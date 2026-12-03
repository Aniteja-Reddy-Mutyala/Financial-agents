"""GitHub #41: SOX 806 (whistleblower) and 802 (auditor record retention) text. The KB holds the CFR that
implements them (29 CFR part 1980 and 17 CFR 210.2-06), not the statute (18 U.S.C. 1514A/1519/1520).
Offline: parses the shipped kb.json / index and uses fake retrievers; no AWS."""
import json
from pathlib import Path

import numpy as np
import pytest

from agents import retriever_node
from build_embeddings import _reuse_existing
from claim_guards import strip_unretrieved_citations, unsupported_durations
from regime_scope import filter_hits, regime_note, statute_alias
from retriever import Retriever, load_chunks

DATA = Path(__file__).resolve().parent.parent / "data"
KB = {s["id"]: s for s in json.loads((DATA / "kb.json").read_text())}
NEW = ["17 CFR 210.2-06", "29 CFR 1980.100", "29 CFR 1980.102", "29 CFR 1980.103", "29 CFR 1980.114"]


def test_new_sections_parsed_from_ecfr_with_real_text():
    assert all(i in KB for i in NEW)
    assert "seven years" in KB["17 CFR 210.2-06"]["text"] and "workpapers" in KB["17 CFR 210.2-06"]["text"]
    assert "180 days" in KB["29 CFR 1980.103"]["text"]
    assert "retaliat" in KB["29 CFR 1980.102"]["text"]
    assert KB["29 CFR 1980.100"]["part"] == "29"


class _Emb:
    """The chunk's own cached vector stands in for the query embedding."""

    v = None

    def embed_query(self, q):
        return self.v


def test_shipped_index_covers_every_chunk_and_new_sections_retrieve_themselves():
    chunks = load_chunks(DATA / "kb.json")
    matrix = np.load(DATA / "embeddings.npz")["matrix"]
    meta = json.loads((DATA / "embeddings_meta.json").read_text())
    assert len(chunks) == len(matrix) == len(meta)
    assert [c.chunk_id for c in chunks] == [m["chunk_id"] for m in meta]
    emb = _Emb()
    r = Retriever.build(embedder=emb)
    for sid in NEW:
        i = next(k for k, c in enumerate(chunks) if c.source_id == sid)
        emb.v = matrix[i].tolist()
        assert sid in [h["source_id"] for h in r.search("x", top_k=3)]


def test_reuse_existing_covers_shipped_index_and_never_raises():
    chunks = load_chunks(DATA / "kb.json")
    done = _reuse_existing(chunks, DATA / "embeddings.npz", DATA / "embeddings_meta.json")
    assert len(done) == len(chunks)
    assert _reuse_existing(chunks, DATA / "missing.npz", DATA / "missing.json") == {}


def test_sox_regime_keeps_part_1980_hits_and_still_drops_other_regimes():
    hits = [{"source_id": s} for s in ("29 CFR 1980.103", "17 CFR 210.2-06", "31 CFR 1010.430", "45 CFR 164.502")]
    assert [h["source_id"] for h in filter_hits("sox", hits)] == ["29 CFR 1980.103", "17 CFR 210.2-06"]
    assert "29 CFR 1980" in regime_note("whistleblower protection under SOX")


@pytest.mark.parametrize("q,needle", [
    ("what whistleblower protections does SOX give and what is the complaint deadline", "29 CFR part 1980"),
    ("SOX section 806 retaliation", "29 CFR part 1980"),
    ("how long must audit workpapers be retained under SOX", "17 CFR 210.2-06"),
    ("what happens if records are destroyed to obstruct an investigation under SOX", "17 CFR 210.2-06"),
    ("Sarbanes-Oxley section 802", "17 CFR 210.2-06"),
])
def test_statute_alias_maps_806_and_802_to_the_implementing_cfr(q, needle):
    search, note = statute_alias(q)
    assert needle in note and search


def test_aliases_do_not_fire_without_a_sox_regime_or_break_302_404():
    assert statute_alias("HIPAA record retention") is None
    assert "240.13a-15" in statute_alias("SOX 404")[1]


class _Hits:
    def search(self, q, top_k=3, prefer=(), demote=()):
        return [{"source_id": "29 CFR 1980.103", "title": "t", "text": "x", "score": 0.7},
                {"source_id": "31 CFR 1010.430", "title": "t", "text": "x", "score": 0.6}]


def test_retriever_node_keeps_part_1980_for_a_sox_query():
    st = {"query": "SOX whistleblower", "regime": "sox", "trace": [],
          "plan": {"retrieval_query": "SOX whistleblower", "top_k": 3, "prefer": (), "demote": (), "extra_query": ""}}
    out = retriever_node(st, retriever=_Hits())
    assert [h["source_id"] for h in out["evidence"]] == ["29 CFR 1980.103"]


def test_citation_guard_accepts_retrieved_part_1980_and_strips_invented_ones():
    ans = "Complaints go to OSHA within 180 days under 29 CFR 1980.103. See also 29 CFR 1980.999 for more."
    out = strip_unretrieved_citations(ans, ["29 CFR 1980.103"])
    assert "1980.103" in out and "1980.999" not in out


def test_duration_guard_allows_the_seven_year_retention_period_from_evidence():
    ev = [KB["17 CFR 210.2-06"]["text"]]
    assert unsupported_durations("Auditors keep workpapers for seven years.", ev) == set()
    assert unsupported_durations("Auditors keep workpapers for five years.", ev) == {(5, "year")}


def test_obstruction_and_company_records_hints_do_not_misapply_the_cfr():
    _, destroy = statute_alias("Under SOX, what happens to someone who destroys records to obstruct an investigation?")
    assert "18 U.S.C. 1519" in destroy and "do not cite it" in destroy
    _, own = statute_alias("SOX: how many years must a public company retain its accounting records and emails?")
    assert "not the public company" in own
