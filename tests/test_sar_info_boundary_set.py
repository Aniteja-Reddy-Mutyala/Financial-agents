"""Integrity of the issue #25 sar_filing/info_sharing boundary sets
(eval/intent_sar_info_boundary_dev.json, ..._heldout.json) and their offline
runner. No network, no LLM. The sets are for measurement only."""
import json
import sys
from pathlib import Path

EVAL = Path(__file__).resolve().parent.parent / "eval"
sys.path.insert(0, str(EVAL))

import run_sar_info_boundary as runner  # noqa: E402
from classifier import IntentClassifier  # noqa: E402

LABELS = {"sar_filing", "info_sharing"}


def _load(name):
    return json.loads((EVAL / name).read_text())["cases"]


def test_sets_are_large_enough_and_well_formed():
    dev, held = _load(runner.SETS[0]), _load(runner.SETS[1])
    assert len(dev) >= 30 and len(held) >= 20
    for c in dev + held:
        assert c["label"] in LABELS
        assert c["label"] in c["accept"] and set(c["accept"]) <= LABELS
        assert c["tier"] in {"clear", "boundary"}
        assert c["basis"]
        # clear cases accept exactly one label, boundary cases accept both
        assert len(c["accept"]) == (1 if c["tier"] == "clear" else 2)


def test_sets_balanced_and_have_both_tiers():
    for name in runner.SETS:
        cases = _load(name)
        for label in LABELS:
            assert sum(c["label"] == label for c in cases) >= 8
        assert {c["tier"] for c in cases} == {"clear", "boundary"}


def test_no_duplicates_and_no_overlap_with_other_intent_sets():
    queries = [c["q"].strip().lower() for n in runner.SETS for c in _load(n)]
    assert len(queries) == len(set(queries))
    others = set()
    for f in ("intent_dev.json", "intent_heldout.json", "intent_sar_info_fresh.json"):
        for qs in json.loads((EVAL / f).read_text()).values():
            others.update(q.strip().lower() for q in qs)
    assert not set(queries) & others


def test_score_counts_strict_and_lenient():
    class Stub:
        def predict(self, q):
            return {"intent": "info_sharing"}

    cases = [
        {"q": "a", "label": "sar_filing", "accept": ["sar_filing"], "tier": "clear"},
        {"q": "b", "label": "sar_filing", "accept": ["sar_filing", "info_sharing"], "tier": "boundary"},
        {"q": "c", "label": "info_sharing", "accept": ["info_sharing"], "tier": "clear"},
    ]
    stats, errors = runner.score(Stub(), cases)
    assert stats["clear"] == [2, 1, 1]
    assert stats["boundary"] == [1, 0, 1]
    assert len(errors) == 2


def test_runner_runs_on_real_classifier():
    clf = IntentClassifier()
    for name in runner.SETS:
        stats, _ = runner.score(clf, _load(name))
        assert sum(v[0] for v in stats.values()) >= 16  # the fresh set has 16 queries
