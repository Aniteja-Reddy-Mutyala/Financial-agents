"""Offline tests for eval/build_noise_variants.py and the frozen
eval/routing_noise_variants.json it writes. No network, no LLM."""
import importlib.util
import json
import re
from pathlib import Path

EVAL = Path(__file__).resolve().parent.parent / "eval"
spec = importlib.util.spec_from_file_location("build_noise_variants", EVAL / "build_noise_variants.py")
bnv = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bnv)

OUT = json.loads((EVAL / "routing_noise_variants.json").read_text())
SOURCES = {}
for fname in bnv.SOURCES:
    for it in json.loads((EVAL / fname).read_text())["items"]:
        SOURCES[(fname, it["id"])] = it

TOKEN_RE = re.compile(r"\S*(?:\d|@)\S*")


def test_deterministic():
    assert bnv.build() == bnv.build()


def test_output_file_matches_regeneration():
    assert OUT == json.loads(json.dumps(bnv.build(), ensure_ascii=False))


def test_labels_unchanged_and_complete():
    assert len(OUT["items"]) == len(SOURCES)
    for it in OUT["items"]:
        src = SOURCES[(it["source_file"], it["source_id"])]
        for k in src:
            if k not in ("query", "id"):
                assert it[k] == src[k], (it["id"], k)


def test_digits_ids_emails_preserved():
    for it in OUT["items"]:
        src = SOURCES[(it["source_file"], it["source_id"])]["query"]
        for tok in TOKEN_RE.findall(src):
            assert tok in it["query"].split(), (it["id"], tok)
        assert re.findall(r"\d+", src) == re.findall(r"\d+", it["query"])


def test_variant_differs_unless_none_or_short():
    kinds = set()
    for it in OUT["items"]:
        src = SOURCES[(it["source_file"], it["source_id"])]["query"]
        kinds.add(it["noise_kind"])
        if it["noise_kind"] == "none":
            assert it["query"] == src
        else:
            assert it["query"] != src
        if len(src.split()) <= 3:
            assert it["noise_kind"] == "none"
    assert kinds >= set(bnv.KINDS)


def test_meta_fingerprints():
    m = OUT["meta"]
    assert m["seed"] == 1234 and m["n"] == len(OUT["items"])
    assert set(m["source_sha256"]) == set(bnv.SOURCES)
