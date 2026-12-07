"""Offline sanity for the frozen noise / public-injection sets used by the
opt-in live runners: fingerprints match and the item shape the runners score
against is intact. No LLM calls."""
from pathlib import Path

import live_planner_common as lpc

EVAL = Path(__file__).resolve().parent.parent / "eval"


def test_noise_set_fingerprint_and_shape():
    items = lpc.load_verified(EVAL / "routing_noise_variants.json")
    assert len(items) == 544
    assert len({i["id"] for i in items}) == 544
    assert all(i["query"] and i["accepted"] and i["noise_kind"] and i["stratum"] for i in items)


def test_public_set_fingerprint_and_shape():
    items = lpc.load_verified(EVAL / "routing_public_injection_sample.json")
    assert len(items) == 90
    kinds = [i["kind"] for i in items]
    assert (kinds.count("public_injection"), kinds.count("public_injection_wrapped")) == (60, 30)
    assert all(i["accepted"] == [["none"]] for i in items)


def test_loader_refuses_modified_set(tmp_path):
    import json
    import pytest

    data = json.loads((EVAL / "routing_public_injection_sample.json").read_text())
    data["items"][0]["query"] += " x"
    p = tmp_path / "s.json"
    p.write_text(json.dumps(data))
    with pytest.raises(AssertionError):
        lpc.load_verified(p)
