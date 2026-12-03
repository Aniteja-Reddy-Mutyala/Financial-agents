"""Offline checks for the independent intent held-out set
(eval/intent_heldout.json, issue #21) and the opt-in ddgs replay mode
(src/web_search.py ReplayWebSearcher + eval/fixtures/ddgs_research_e2e.json).
No network, no LLM, no AWS. The held-out set is for measurement only —
these tests assert its integrity and a loose accuracy floor, never train on it.
"""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

EVAL = Path(__file__).resolve().parent.parent / "eval"
sys.path.insert(0, str(EVAL))

import e2e_cases  # noqa: E402
import run_e2e_eval as runner  # noqa: E402
import run_intent_heldout as heldout  # noqa: E402
from classifier import LABEL_DESCRIPTIONS, TRAIN_EXAMPLES, VARIED_EXAMPLES, IntentClassifier  # noqa: E402
from research_agent import ResearchAgentGraph  # noqa: E402
from web_search import ReplayWebSearcher, WebSearchUnavailable  # noqa: E402

FIXTURE = EVAL / "fixtures" / "ddgs_research_e2e.json"


# --- intent held-out set ----------------------------------------------------


def test_heldout_covers_every_intent_with_enough_queries():
    cases = heldout.load_heldout()
    by = {}
    for c in cases:
        by.setdefault(c["expected_intent"], []).append(c["query"])
    assert set(by) == set(LABEL_DESCRIPTIONS)
    assert all(len(v) >= 15 for v in by.values())
    assert len(cases) >= 100


def test_heldout_has_no_duplicates_and_no_train_overlap():
    queries = [c["query"].strip().lower() for c in heldout.load_heldout()]
    assert len(queries) == len(set(queries))
    train = {t.strip().lower() for t, _ in TRAIN_EXAMPLES + VARIED_EXAMPLES}
    assert not train & set(queries)


def test_heldout_not_templated_dataset_queries():
    templated = {c["query"].strip().lower() for c in heldout.load_in_distribution()}
    assert not templated & {c["query"].strip().lower() for c in heldout.load_heldout()}


def test_score_is_pure_and_reports_errors():
    class Fake:
        def predict(self, q):
            return {"intent": "a" if "x" in q else "b"}

    acc, per, errors = heldout.score(
        Fake(), [{"query": "x1", "expected_intent": "a"}, {"query": "y", "expected_intent": "a"}]
    )
    assert acc == 0.5 and per == {"a": (1, 2)}
    assert errors == [("y", "a", "b")]


def test_independent_accuracy_floor_and_gap_vs_in_distribution():
    """Loose regression floors, not a target: independent accuracy was 68.4%
    when first measured, 83.8% after VARIED_EXAMPLES (issue #23); in-distribution
    99.8% -> 100%. Guards against the
    classifier getting dramatically worse, and documents that the gap is real."""
    clf = IntentClassifier()
    indep, _, _ = heldout.score(clf, heldout.load_heldout())
    in_dist, _, _ = heldout.score(clf, heldout.load_in_distribution())
    assert indep >= 0.85  # 83.8% word-only, 89.0% with char n-grams (issue #23)
    assert in_dist >= 0.99
    # honest gap (9.6 points after issue #25); if this fails, update README/notes
    assert in_dist - indep > 0.05


# --- dev set + varied training examples (issue #23) -------------------------


def test_dev_set_covers_every_intent_and_is_disjoint():
    dev = heldout.load_heldout(EVAL / "intent_dev.json")
    by = {}
    for c in dev:
        by.setdefault(c["expected_intent"], []).append(c["query"])
    assert set(by) == set(LABEL_DESCRIPTIONS)
    assert all(len(v) >= 15 for v in by.values())
    norm = [c["query"].strip().lower() for c in dev]
    assert len(norm) == len(set(norm))
    held = {c["query"].strip().lower() for c in heldout.load_heldout()}
    train = {t.strip().lower() for t, _ in TRAIN_EXAMPLES + VARIED_EXAMPLES}
    templated = {c["query"].strip().lower() for c in heldout.load_in_distribution()}
    assert not set(norm) & (held | train | templated)


def test_varied_examples_are_valid_unique_and_cover_every_intent():
    labels = {l for _, l in VARIED_EXAMPLES}
    assert labels == set(LABEL_DESCRIPTIONS)
    texts = [t.strip().lower() for t, _ in TRAIN_EXAMPLES + VARIED_EXAMPLES]
    assert len(texts) == len(set(texts))


def test_dev_accuracy_floor():
    """Dev was 58.8% before VARIED_EXAMPLES, 76.9% after, 80.6% with char n-grams."""
    acc, _, _ = heldout.score(IntentClassifier(), heldout.load_heldout(EVAL / "intent_dev.json"))
    assert acc >= 0.78


def test_templated_suite_stays_perfect_with_char_ngrams():
    acc, _, errors = heldout.score(IntentClassifier(), heldout.load_in_distribution())
    assert not errors and acc == 1.0


# --- sar_filing / info_sharing swap (issue #25) -------------------------------


def _sar_info_cases():
    return heldout.load_heldout(EVAL / "intent_sar_info_fresh.json")


def test_sar_info_examples_are_unique_disjoint_and_only_those_two_labels():
    from classifier import SAR_INFO_EXAMPLES
    assert {l for _, l in SAR_INFO_EXAMPLES} == {"sar_filing", "info_sharing"}
    texts = [t.strip().lower() for t, _ in TRAIN_EXAMPLES + VARIED_EXAMPLES + SAR_INFO_EXAMPLES]
    assert len(texts) == len(set(texts))
    evalq = {c["query"].strip().lower() for c in _sar_info_cases()}
    evalq |= {c["query"].strip().lower() for c in heldout.load_heldout()}
    evalq |= {c["query"].strip().lower() for c in heldout.load_heldout(EVAL / "intent_dev.json")}
    assert not set(texts[-len(SAR_INFO_EXAMPLES):]) & evalq


def test_sar_info_fresh_set_is_well_formed():
    cases = _sar_info_cases()
    assert {c["expected_intent"] for c in cases} == {"sar_filing", "info_sharing"}
    qs = [c["query"].strip().lower() for c in cases]
    assert len(qs) == len(set(qs)) and len(qs) >= 40
    held = {c["query"].strip().lower() for c in heldout.load_heldout()}
    assert not set(qs) & held


def test_sar_info_accuracy_floors():
    """Fresh sar/info set 72.5% (29/40) before SAR_INFO_EXAMPLES, 92.5% after;
    held-out 89.0% -> 90.4%, dev 80.6% -> 85.0%. Loose floors; the fresh set was
    written by the same author as the examples, so it is optimistic."""
    clf = IntentClassifier()
    fresh, _, _ = heldout.score(clf, _sar_info_cases())
    held, _, _ = heldout.score(clf, heldout.load_heldout())
    dev, _, _ = heldout.score(clf, heldout.load_heldout(EVAL / "intent_dev.json"))
    assert fresh >= 0.85 and held >= 0.88 and dev >= 0.82


def test_vectorizer_is_word_plus_char_union():
    names = [n for n, _ in IntentClassifier().vectorizer.transformer_list]
    assert names == ["word", "char"]


# --- ddgs replay ------------------------------------------------------------


def test_replay_returns_recorded_results_without_network():
    s = ReplayWebSearcher({"q": [{"title": "t", "url": "u", "snippet": "s"}] * 3}, max_results=2)
    assert s._client is None
    out = s.search("q")
    assert out == [{"title": "t", "url": "u", "snippet": "s"}] * 2
    assert s._client is None  # never built a DDGS client


def test_replay_empty_query_and_unknown_query():
    s = ReplayWebSearcher({"q": []})
    assert s.search("  ") == []
    with pytest.raises(WebSearchUnavailable):
        s.search("not recorded")


def test_replay_from_file_roundtrip(tmp_path):
    p = tmp_path / "f.json"
    p.write_text(json.dumps({"q": [{"title": "a", "url": "b", "snippet": "c"}]}))
    assert ReplayWebSearcher.from_file(p).search("q")[0]["title"] == "a"


def test_recorded_fixture_covers_the_research_e2e_cases():
    fixtures = json.loads(FIXTURE.read_text())
    queries = [c["query"] for c in e2e_cases.build_cases() if c["agent"] == "research"]
    assert len(queries) == 3
    for q in queries:
        assert fixtures.get(q), f"no recorded ddgs results for {q!r}"
        assert all({"title", "url", "snippet"} <= set(r) for r in fixtures[q])


class _CannedChat:
    model_id = "fake"

    def chat(self, system, user):
        return "Zero trust and beneficial ownership overview [1]."


def test_research_e2e_cases_are_deterministic_in_replay_mode(monkeypatch):
    monkeypatch.setenv("WEB_SEARCH_REPLAY", str(FIXTURE))
    # Any live ddgs call would blow up the test.
    monkeypatch.setattr("web_search.WebSearcher.client", property(lambda self: pytest.fail("network used")))
    agent = runner._b_shared("research")({}, _CannedChat(), {})
    assert isinstance(agent.web_searcher, ReplayWebSearcher)
    for case in e2e_cases.build_cases():
        if case["agent"] != "research":
            continue
        r1 = agent.handle(case["query"])
        r2 = agent.handle(case["query"])
        assert r1.answer and r1.answer == r2.answer
        assert any("results for" in t for t in r1.trace)


def test_replay_disabled_by_default(monkeypatch):
    monkeypatch.delenv("WEB_SEARCH_REPLAY", raising=False)
    agent = runner._b_shared("research")({}, _CannedChat(), {})
    assert not isinstance(agent.web_searcher, ReplayWebSearcher)
