"""Offline (free, deterministic) sar_filing vs info_sharing measurement for issue #25.
Sets: eval/intent_sar_info_boundary_dev.json and ..._heldout.json (written before
any change; tier clear = one label plainly right, tier boundary = either label
is defensible, see each case's `accept`). Reports strict accuracy (gold label)
and lenient accuracy (any accepted label) per tier.
Usage: python3 eval/run_sar_info_boundary.py [--show-errors]
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))

from classifier import IntentClassifier  # noqa: E402

SETS = ("intent_sar_info_boundary_dev.json", "intent_sar_info_boundary_heldout.json",
        "intent_sar_info_boundary_fresh.json")  # fresh = third held-out set, written before the planner-field run


def score(clf, cases):
    stats = defaultdict(lambda: [0, 0, 0])  # tier -> [n, strict, lenient]
    errors = []
    for c in cases:
        got = clf.predict(c["q"])["intent"]
        s = stats[c["tier"]]
        s[0] += 1
        s[1] += got == c["label"]
        s[2] += got in c["accept"]
        if got != c["label"]:
            errors.append((c["tier"], c["label"], got, c["q"]))
    return stats, errors


def main():
    clf = IntentClassifier()
    for name in SETS:
        cases = json.loads((HERE / name).read_text())["cases"]
        stats, errors = score(clf, cases)
        n = sum(v[0] for v in stats.values())
        print(f"\n{name}: strict {sum(v[1] for v in stats.values())}/{n}, "
              f"lenient {sum(v[2] for v in stats.values())}/{n}")
        for tier, (tn, st, le) in sorted(stats.items()):
            print(f"  {tier:9s} n={tn} strict {st} lenient {le}")
        if "--show-errors" in sys.argv:
            for tier, gold, got, q in errors:
                print(f"  [{tier}] {gold} -> {got}: {q}")


if __name__ == "__main__":
    main()
