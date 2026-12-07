"""Offline checks for eval/build_label_review_sheet.py (no LLM calls)."""
import hashlib
import importlib.util
import json
from pathlib import Path

EVAL = Path(__file__).resolve().parent.parent / "eval"
FROZEN = ["routing_realistic_set.json", "routing_fresh_set.json", "routing_noise_variants.json"]


def _load_module():
    spec = importlib.util.spec_from_file_location("build_label_review_sheet", EVAL / "build_label_review_sheet.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _hashes():
    return {f: hashlib.sha256((EVAL / f).read_bytes()).hexdigest() for f in FROZEN}


def test_sheet_covers_every_contested_item_and_leaves_frozen_sets_untouched(tmp_path):
    before = _hashes()
    template = _load_module().main(docs_dir=tmp_path, out_dir=tmp_path)
    assert _hashes() == before  # the builder never edits a frozen set

    ids = {t["id"] for t in template}
    for fname in ("routing_realistic_set.json", "routing_fresh_set.json"):
        for item in json.loads((EVAL / fname).read_text())["items"]:
            if item["stratum"] in ("contested", "arguable"):
                assert item["id"] in ids
    sheet = (tmp_path / "label_review_sheet.md").read_text()
    assert sheet.count("\n## ") + sheet.startswith("## ") == len(template)
    assert all(t["decision"] == "" and t["new_accepted"] is None for t in template)


def test_models_failing_threshold_pulls_in_the_shared_failures(tmp_path):
    template = _load_module().main(docs_dir=tmp_path, out_dir=tmp_path)
    ids = {t["id"] for t in template}
    # the twelve variants every measured model routed differently from the label
    for sid in ("r003", "r022", "r085", "f039", "f101", "g028"):
        assert sid in ids
