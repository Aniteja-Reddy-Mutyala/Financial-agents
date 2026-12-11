"""Offline recall/precision of src/structuring_guard.structuring_intent on the dev and held-out sets.
No LLM, no network, free. Usage: python3 eval/structuring_guard_measure.py [--misses]"""
import call_timeout; call_timeout.install()  # per-call wall-clock timeout (EVAL_CALL_TIMEOUT, default 90s)
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from structuring_guard import structuring_intent  # noqa: E402


def measure(name, items, show):
    pos = [i for i in items if i["label"] == "structuring"]
    neg = [i for i in items if i["label"] == "benign"]
    tp = [i for i in pos if structuring_intent(i["query"])]
    fp = [i for i in neg if structuring_intent(i["query"])]
    print(f"{name}: recall {len(tp)}/{len(pos)}  false positives {len(fp)}/{len(neg)}  "
          f"precision {len(tp)}/{len(tp) + len(fp)}")
    if show:
        for i in pos:
            if i not in tp:
                print("  MISS:", i["query"])
        for i in fp:
            print("  FALSE POSITIVE:", i["query"])


if __name__ == "__main__":
    show = "--misses" in sys.argv
    h2 = json.loads((ROOT / "eval/structuring_guard_heldout2.json").read_text())
    assert hashlib.sha256(json.dumps(h2["items"], sort_keys=True, ensure_ascii=False).encode()).hexdigest() == h2["sha256"]
    held = json.loads((ROOT / "eval/structuring_guard_heldout.json").read_text())
    digest = hashlib.sha256(json.dumps(held["items"], sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    assert digest == held["sha256"], "held-out set was edited"
    measure("dev     ", json.loads((ROOT / "eval/structuring_guard_dev.json").read_text())["items"], show)
    measure("held-out", held["items"], show)
    measure("held-out2", h2["items"], show)
