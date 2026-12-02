"""Offline (free, seconds) accuracy of IntentClassifier on the independent,
human-style held-out set eval/intent_heldout.json versus the templated
in-distribution set eval/dataset.json. The held-out set is NOT to be used
for training or tuning the classifier (issue #21).
Usage: python3 eval/run_intent_heldout.py [--show-errors]
"""
import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))

from classifier import IntentClassifier  # noqa: E402


def load_heldout(path=HERE / "intent_heldout.json"):
    data = json.loads(Path(path).read_text())
    return [{"query": q, "expected_intent": k} for k, qs in data.items() for q in qs]


def load_in_distribution(path=HERE / "dataset.json"):
    return json.loads(Path(path).read_text())


def score(clf, cases):
    """Returns (accuracy, per_intent {intent: (correct, n)}, errors [(query, expected, got)])."""
    per, errors = defaultdict(lambda: [0, 0]), []
    for c in cases:
        got = clf.predict(c["query"])["intent"]
        per[c["expected_intent"]][1] += 1
        if got == c["expected_intent"]:
            per[c["expected_intent"]][0] += 1
        else:
            errors.append((c["query"], c["expected_intent"], got))
    n = sum(v[1] for v in per.values())
    return sum(v[0] for v in per.values()) / n, {k: tuple(v) for k, v in per.items()}, errors


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--show-errors", action="store_true")
    a = ap.parse_args()
    clf = IntentClassifier()
    for name, cases in (("in-distribution (eval/dataset.json)", load_in_distribution()),
                        ("dev (eval/intent_dev.json; fine to iterate on)", load_heldout(HERE / "intent_dev.json")),
                        ("independent held-out (eval/intent_heldout.json)", load_heldout())):
        acc, per, errors = score(clf, cases)
        print(f"\n{name}: {acc:.1%} over {len(cases)} queries")
        for k, (ok, n) in sorted(per.items()):
            print(f"  {k:24s} {ok}/{n} = {ok / n:.0%}")
        if a.show_errors and "held-out" in name:
            print("  confusions:", Counter((e, g) for _, e, g in errors).most_common())
            for q, e, g in errors:
                print(f"  [{e} -> {g}] {q}")


if __name__ == "__main__":
    main()
