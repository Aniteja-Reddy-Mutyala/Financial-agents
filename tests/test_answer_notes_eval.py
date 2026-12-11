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


class _G:
    def __init__(self, replies):
        self.replies, self.calls = list(replies), 0

    def handle(self, q):
        from types import SimpleNamespace
        self.calls += 1
        answer, trace = self.replies.pop(0)
        return SimpleNamespace(answer=answer, trace=trace)


def test_handle_valid_retries_static_fallback_and_gives_up(monkeypatch):
    monkeypatch.setattr("time.sleep", lambda s: None)
    g = _G([("template answer", ["Summarizer: LLM unavailable (429); using template fallback"]), ("real answer", [])])
    assert r._handle_valid(g, "q", 0).answer == "real answer" and g.calls == 2
    g = _G([("", [])] * 3)
    assert r._handle_valid(g, "q", 0) is None  # throttled/empty after every attempt: not counted


def test_baseline_condition_turns_off_only_domain_notes():
    import answer_hints as ah
    q = "Can we respond to a subpoena for patient health records?"
    ids = ["45 CFR 164.512"]
    assert ah.domain_notes(q, ids)  # the note exists...
    off = r._hints_without_domain_notes(q, "hipaa_privacy_security", ids)
    assert "satisfactory assurance" not in off  # ...and is absent in the baseline condition
    assert ah.domain_notes(q, ids)  # restored afterwards
