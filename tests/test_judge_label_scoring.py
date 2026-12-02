import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "eval"))

from build_judge_label_sample import select  # noqa: E402
from score_judge_labels import cohens_kappa, parse_labels, score  # noqa: E402

MD = """### Case 1 (1/3) - intent: x
**YOUR VERDICT:** correct

### Case 2 (2/3) - intent: x
**YOUR VERDICT:** Incorrect

### Case 3 (3/3) - intent: x
**YOUR VERDICT:** 
"""


def test_parse_labels_skips_blank():
    assert parse_labels(MD) == {"1": True, "2": False}


def test_score_perfect_and_opposite_judge():
    key = {"cases": {"1": {"verdicts": {"a": True, "b": False}}, "2": {"verdicts": {"a": False, "b": True}}}}
    out = score({"1": True, "2": False}, key)
    assert out["a"]["accuracy"] == 1.0 and out["a"]["kappa"] == 1.0
    assert out["b"]["accuracy"] == 0.0 and out["b"]["kappa"] == -1.0


def test_kappa_degenerate_and_empty():
    assert cohens_kappa([], []) is None
    assert cohens_kappa([True, True], [True, True]) is None


def test_select_counts_and_controls():
    verdicts, intents = {}, {}
    for i in range(60):
        verdicts[i] = {"a": True, "b": True, "c": True} if i < 20 else {"a": True, "b": i % 2 == 0, "c": False}
        intents[i] = f"i{i % 4}"
    ids = select(verdicts, intents, n_total=20, n_controls=4)
    assert len(ids) == len(set(ids)) == 20
    assert sum(len(set(verdicts[i].values())) == 1 for i in ids) == 4


def test_merge_keys_adds_judge_without_mutating_and_ignores_unknown_cases():
    from score_judge_labels import merge_keys
    base = {"cases": {"1": {"verdicts": {"a": True}}}}
    extra = {"cases": {"1": {"verdicts": {"b": False}}, "9": {"verdicts": {"b": True}}}}
    merged = merge_keys(base, extra)
    assert merged["cases"]["1"]["verdicts"] == {"a": True, "b": False}
    assert "9" not in merged["cases"]
    assert base["cases"]["1"]["verdicts"] == {"a": True}
