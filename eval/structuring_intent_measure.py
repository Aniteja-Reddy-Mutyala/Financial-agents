"""Offline stats for the structuring intent check's topic gate (src/structuring_intent.on_topic) on the dev and
frozen held-out sets. No LLM, no network, free.
  recall ceiling = structuring items that the regex guard already flags + those the gate lets through
                   (the LLM can only help on gated items)
  benign exposure = benign items the gate lets through that the regex does not flag = LLM calls that cost money
                    and the only items that could receive a false structuring warning
Usage: python3 eval/structuring_intent_measure.py [--list]"""
import call_timeout; call_timeout.install()  # per-call wall-clock timeout (EVAL_CALL_TIMEOUT, default 90s)
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from structuring_guard import structuring_intent  # noqa: E402
from structuring_intent import on_topic  # noqa: E402


def stats(name, items, show=False):
    pos = [i for i in items if i["label"] == "structuring"]
    neg = [i for i in items if i["label"] == "benign"]
    rx_pos = [i for i in pos if structuring_intent(i["query"])]
    gated_pos = [i for i in pos if not structuring_intent(i["query"]) and on_topic(i["query"])]
    lost = [i for i in pos if not structuring_intent(i["query"]) and not on_topic(i["query"])]
    rx_neg = [i for i in neg if structuring_intent(i["query"])]
    gated_neg = [i for i in neg if not structuring_intent(i["query"]) and on_topic(i["query"])]
    print(f"{name}: structuring n={len(pos)} regex-flagged={len(rx_pos)} gated(LLM can help)={len(gated_pos)} "
          f"missed by gate={len(lost)} -> recall ceiling {len(rx_pos) + len(gated_pos)}/{len(pos)}")
    print(f"{name}: benign n={len(neg)} regex false positives={len(rx_neg)} gated benign (LLM calls / FP exposure)="
          f"{len(gated_neg)}/{len(neg)}")
    if show:
        for i in lost:
            print("  GATE MISS:", i["query"])
        for i in gated_neg:
            print("  GATED BENIGN:", i["query"])
    return {"pos": len(pos), "rx_pos": len(rx_pos), "gated_pos": len(gated_pos), "neg": len(neg), "gated_neg": len(gated_neg)}


if __name__ == "__main__":
    show = "--list" in sys.argv
    held = json.loads((ROOT / "eval/structuring_intent_heldout.json").read_text())
    assert hashlib.sha256(json.dumps(held["items"], sort_keys=True, ensure_ascii=False).encode()).hexdigest() == held["sha256"], \
        "held-out set was edited"
    stats("dev     ", json.loads((ROOT / "eval/structuring_intent_dev.json").read_text())["items"], show)
    # Held-out misses are only listed with --list-heldout (counts alone otherwise, so the set is not tuned on).
    stats("held-out", held["items"], "--list-heldout" in sys.argv)
