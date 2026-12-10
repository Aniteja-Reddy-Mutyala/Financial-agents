"""GitHub #41: a SOX question that never says "SOX" is recognised by its evidence (the single best raw match is a
SOX section), anchored to SOX, and not padded with / answered from BSA content. Fake retriever, no AWS."""
import json
from pathlib import Path

import pytest

from agents import classify_intent_node, is_context_free_followup, planner_node, retriever_node
from answer_hints import answer_hints
from classifier import IntentClassifier
from regime_scope import implied_regime

KB_TEXT = {c["id"]: c["text"] for c in json.loads((Path(__file__).resolve().parent.parent / "data" / "kb.json").read_text())}


class _Hits:
    """Fake retriever: the same fixed hits for every search, same shape as Retriever.search."""

    def __init__(self, hits):
        self.hits = hits

    def search(self, query, top_k=3, **_bias):
        return list(self.hits)[:top_k]


def _hit(sid, score):
    return {"source_id": sid, "title": sid, "text": KB_TEXT.get(sid, "x"), "score": score}


def _run(query, hits):
    state = {"query": query, "trace": []}
    state.update(classify_intent_node(state, intent_clf=IntentClassifier()))
    state.update(planner_node(state))
    state.update(retriever_node(state, retriever=_Hits(hits)))
    return state


def test_implied_regime_needs_a_sox_top_hit_above_the_floor():
    assert implied_regime([_hit("17 CFR 210.2-06", 0.54), _hit("31 CFR 1010.330", 0.4)], 0.25) == "sox"
    assert implied_regime([_hit("29 CFR 1980.103", 0.5)], 0.25) == "sox"
    assert implied_regime([_hit("31 CFR 1010.430", 0.6), _hit("17 CFR 210.2-06", 0.5)], 0.25) is None  # the top hit decides
    assert implied_regime([_hit("17 CFR 210.2-06", 0.2)], 0.25) is None  # below the floor
    assert implied_regime([_hit("45 CFR 164.312", 0.7)], 0.25) is None  # HIPAA/BSA/FDA are never implied
    assert implied_regime([], 0.25) is None
    assert implied_regime(None, 0.25) is None


def test_unnamed_sox_question_is_anchored_and_drops_other_regimes():
    q = "How many years must an audit firm retain review records after concluding the review?"
    s = _run(q, [_hit("17 CFR 210.2-06", 0.79), _hit("31 CFR 1010.430", 0.43), _hit("31 CFR 1010.420", 0.4)])
    assert s["regime"] == "sox"
    assert s["intent"]["intent"] == "sox_internal_controls"  # not the classifier's "recordkeeping"
    assert [h["source_id"] for h in s["evidence"]] == ["17 CFR 210.2-06"]
    assert s["regime_dropped"] == 2
    assert "Sarbanes-Oxley" in answer_hints(q, "x", ["17 CFR 210.2-06"], regime="sox")  # the honest-gap note reaches the model


def test_unnamed_bsa_question_is_not_steered_to_sox():
    s = _run("how long do we keep wire transfer records", [_hit("31 CFR 1010.430", 0.7), _hit("17 CFR 210.2-06", 0.4)])
    assert s["regime"] is None
    assert s["evidence"][0]["source_id"] == "31 CFR 1010.430"


def test_a_named_regime_is_never_overridden_by_the_evidence():
    s = _run("how long to keep records under HIPAA", [_hit("17 CFR 210.2-06", 0.7), _hit("45 CFR 164.316", 0.6)])
    assert s["regime"] == "hipaa"


def test_no_implied_regime_when_the_retriever_returns_nothing():
    s = _run("how long to keep audit papers", [])
    assert s["regime"] is None and s["evidence"] == []


def test_auditor_wording_is_not_a_contextless_followup():
    assert not is_context_free_followup("How long do auditors have to hold on to their working papers?")
    assert is_context_free_followup("how long do we need to keep them")
