"""Score each judge against the hand labels in eval/judge_label_sample.md.

Fill in `YOUR VERDICT: correct|incorrect` per case, then:
    python3 eval/score_judge_labels.py [label_file] [key_file] [extra_key_file ...]
Reports, per judge, accuracy vs your labels and Cohen's kappa (blank/other
verdicts are skipped). Offline, no model calls.
"""
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
CASE_RE = re.compile(r"^### Case (\d+)\b")
VERDICT_RE = re.compile(r"^\*\*YOUR VERDICT:\*\*\s*(.*)$")


def parse_labels(text):
    """{case_id: True|False} for cases with a filled-in correct/incorrect verdict."""
    labels, cur = {}, None
    for line in text.splitlines():
        m = CASE_RE.match(line)
        if m:
            cur = m.group(1)
            continue
        m = VERDICT_RE.match(line.strip())
        if m and cur is not None:
            v = m.group(1).strip().lower().strip("*` ")
            if v in ("correct", "incorrect"):
                labels[cur] = v == "correct"
    return labels


def cohens_kappa(a, b):
    n = len(a)
    if n == 0:
        return None
    po = sum(x == y for x, y in zip(a, b)) / n
    pa, pb = sum(a) / n, sum(b) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return None if pe == 1 else (po - pe) / (1 - pe)


def merge_keys(key, *extra_keys):
    """Add the verdicts from extra key files (same {"cases": {id: {"verdicts": {...}}}}
    shape) into a copy of `key`; cases missing from `key` are ignored."""
    merged = json.loads(json.dumps(key))
    for extra in extra_keys:
        for cid, c in extra.get("cases", {}).items():
            if cid in merged["cases"]:
                merged["cases"][cid]["verdicts"].update(c["verdicts"])
    return merged


def score(labels, key):
    out = {}
    judges = sorted({j for c in key["cases"].values() for j in c["verdicts"]})
    for j in judges:
        ids = [c for c in labels if c in key["cases"]]
        mine = [labels[c] for c in ids]
        theirs = [key["cases"][c]["verdicts"][j] for c in ids]
        n = len(ids)
        out[j] = {"n": n, "accuracy": (sum(x == y for x, y in zip(mine, theirs)) / n) if n else None,
                  "kappa": cohens_kappa(mine, theirs)}
    return out


if __name__ == "__main__":
    label_file = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "judge_label_sample.md"
    key_file = Path(sys.argv[2]) if len(sys.argv) > 2 else HERE / "judge_label_key.json"
    labels = parse_labels(label_file.read_text())
    key = merge_keys(json.loads(key_file.read_text()),
                     *(json.loads(Path(p).read_text()) for p in sys.argv[3:]))
    print(f"{len(labels)} labelled cases; you said correct for {sum(labels.values())}.")
    for j, s in score(labels, key).items():
        acc = "n/a" if s["accuracy"] is None else f"{s['accuracy']:.0%}"
        k = "n/a" if s["kappa"] is None else f"{s['kappa']:.2f}"
        print(f"{j:16s} n={s['n']:2d} agreement={acc:>4s} kappa={k}")
