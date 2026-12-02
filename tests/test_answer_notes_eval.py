"""eval/run_answer_notes.py scoring + held-out file integrity (no LLM, no AWS)."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "eval"))
import run_answer_notes as r  # noqa: E402

CASES = json.loads((Path(r.HERE) / "answer_notes_heldout.json").read_text())


def test_heldout_shape():
    assert len(CASES) == 30 and len({c["id"] for c in CASES}) == 30
    assert sum(c["kind"] == "regression" for c in CASES) == 6
    assert all(c["must_contain"] and all(g for g in c["must_contain"]) for c in CASES)


def test_note_fires_labels_match_domain_notes():
    from answer_hints import domain_notes
    ids = ["31 CFR 1020.320", "31 CFR 1020.210", "45 CFR 164.512"]
    for c in CASES:
        if c["kind"] == "note":
            assert bool(domain_notes(c["query"], ids)) == c["note_fires"], c["id"]


def test_score_requires_every_group_and_retrieval():
    case = {"must_contain": [["164.512(e)"], ["satisfactory assurance"]], "section": "164.512"}
    good = "See 45 CFR 164.512(e): you need satisfactory assurance.\n\nCitations: x"
    assert r.score(case, good, ["45 CFR 164.512"]) == (True, True)
    assert r.score(case, good, ["45 CFR 164.520"]) == (False, False)
    assert r.score(case, "164.512(e) only", ["45 CFR 164.512"])[0] is False
    assert r.score({**case, "must_not": ["only"]}, good.replace("See", "Only") + " only", ["45 CFR 164.512"])[0] is False
    # text after the Citations footer never counts
    assert r.score(case, "nothing\n\nCitations: 164.512(e) satisfactory assurance", ["45 CFR 164.512"])[0] is False


def test_summarize_groups():
    rows = [(CASES[0], True), (CASES[5], False), (CASES[-1], True)]  # fires, paraphrase, regression
    s = r.summarize(rows)
    assert s["all"] == [2, 3] and s["fires"] == [1, 1] and s["paraphrase"] == [0, 1] and s["regression"] == [1, 1]
