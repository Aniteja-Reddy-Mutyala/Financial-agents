"""Issue #15: the hand-written sub-paragraph query set stays valid against kb.json (offline, no AWS)."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "eval"))

import retrieval_harness as h  # noqa: E402


def _queries():
    data = json.loads((ROOT / "eval" / "chunking_queries.json").read_text())
    return {k: v for k, v in data.items() if not k.startswith("_")}


def test_set_shape_and_sizes():
    qs = _queries()
    assert set(qs) == {"dev", "heldout", "control"}
    assert len(qs["dev"]) >= 15 and len(qs["heldout"]) >= 12 and len(qs["control"]) >= 8
    texts = [it["q"] for items in qs.values() for it in items]
    assert len(texts) == len(set(texts))  # no query shared between dev/held-out/control


def test_gold_sections_and_phrases_exist_in_kb():
    assert h.validate_phrases(_queries()) == []


def test_validate_phrases_flags_a_bad_phrase():
    bad = h.validate_phrases({"dev": [{"q": "x", "section": "45 CFR 164.512", "phrases": ["zzz not in the text"]}]})
    assert bad
