"""GitHub #41: a query that names one regime ("... under SOX") must be answered from that regime's
sections or honestly not at all - never from BSA content, never with a citation that was not retrieved.
Hand-built state, fake retrievers and fake LLMs: no AWS, no network."""
import json
from pathlib import Path

import pytest

from agents import classify_intent_node, escalate_node, planner_node, retriever_node, summarizer_node, verifier_node
from answer_hints import answer_hints
from claim_guards import strip_unretrieved_citations
from classifier import IntentClassifier
from llm_prompts import build_user_message
from regime_scope import anchor_intent, filter_hits, not_covered_reply, query_regime, regime_note, statute_alias

KB_TEXT = {c["id"]: c["text"] for c in json.loads((Path(__file__).resolve().parent.parent / "data" / "kb.json").read_text())}


@pytest.mark.parametrize("q,expected", [
    ("how long audit workpapers retained under SOX?", "sox"),
    ("What does Sarbanes-Oxley section 404 require", "sox"),
    ("HIPAA breach notification deadline", "hipaa"),
    ("do FDA Part 11 records need an audit trail", "fda"),
    ("when must a bank file a SAR", "bsa"),
    ("does SOX or HIPAA apply to this", None),  # two regimes named: no anchor
    ("how long do we need to keep them", None),
    ("", None),
    (None, None),
])
def test_query_regime(q, expected):
    assert query_regime(q) == expected


def test_anchor_replaces_only_a_label_from_another_regime():
    assert anchor_intent("sox", "recordkeeping") == "sox_internal_controls"
    assert anchor_intent("sox", "sar_filing") == "sox_internal_controls"
    assert anchor_intent("hipaa", "ctr_filing") == "hipaa_privacy_security"
    assert anchor_intent("sox", "sox_internal_controls") == "sox_internal_controls"
    assert anchor_intent("bsa", "recordkeeping") == "recordkeeping"  # BSA label kept
    assert anchor_intent("bsa", "sox_internal_controls") == "sox_internal_controls"  # no BSA default label to switch to
    assert anchor_intent(None, "recordkeeping") == "recordkeeping"


def test_filter_hits_keeps_only_the_named_regime():
    hits = [{"source_id": "31 CFR 1010.430"}, {"source_id": "17 CFR 240.13a-15"}, {"source_id": "45 CFR 164.404"}]
    assert [h["source_id"] for h in filter_hits("sox", hits)] == ["17 CFR 240.13a-15"]
    assert len(filter_hits(None, hits)) == 3
    assert filter_hits("sox", [{}, {"source_id": None}]) == []


def test_classify_node_overrides_a_cross_regime_label_and_marks_the_regime():
    class _Clf:  # the real classifier called a SOX workpaper question `recordkeeping` (BSA)
        def predict(self, q):
            return {"intent": "recordkeeping", "description": "BSA recordkeeping requirements", "confidence": 0.3, "has_signal": True}

    out = classify_intent_node({"query": "how long audit workpapers retained under SOX?", "trace": []}, intent_clf=_Clf())
    assert out["regime"] == "sox" and out["intent"]["intent"] == "sox_internal_controls"
    assert "BSA" not in out["intent"]["description"]
    assert any("SOX" in t and "recordkeeping" in t for t in out["trace"])
    # the planner no longer pads the retrieval query with BSA wording or boosts 31 CFR
    plan = planner_node({"query": "how long audit workpapers retained under SOX?", **out})["plan"]
    assert "BSA" not in plan["retrieval_query"] and plan["prefer"] == ("17 CFR", "29 CFR 1980")


def test_classify_node_leaves_unanchored_queries_alone():
    out = classify_intent_node({"query": "how long do we have to file a SAR", "trace": []}, intent_clf=IntentClassifier())
    assert out["regime"] == "bsa" and out["intent"]["intent"] in {"recordkeeping", "ctr_filing", "sar_filing", "aml_program", "info_sharing"}
    out = classify_intent_node({"query": "how long do we need to keep them", "trace": []}, intent_clf=IntentClassifier())
    assert out["regime"] is None


class _Retriever:
    def __init__(self, hits):
        self.hits, self.top_ks = hits, []

    def search(self, query, top_k=3, **_):
        self.top_ks.append(top_k)
        return self.hits[:top_k]


def _hit(sid, score):
    return {"chunk_id": sid + "#0", "source_id": sid, "title": "t", "text": "x", "score": score}


def _state(regime):
    return {"query": "q", "plan": {"retrieval_query": "q", "top_k": 3, "prefer": (), "demote": (), "extra_query": ""}, "regime": regime, "trace": []}


def test_retriever_node_drops_other_regimes_and_reports_how_many():
    r = _Retriever([_hit("31 CFR 1010.430", 0.5), _hit("17 CFR 240.13a-15", 0.4), _hit("31 CFR 1020.320", 0.3)])
    out = retriever_node(_state("sox"), retriever=r)
    assert [h["source_id"] for h in out["evidence"]] == ["17 CFR 240.13a-15"] and out["regime_dropped"] == 2
    assert r.top_ks[0] == 6  # searched wider so the filter does not starve the final cut
    out = retriever_node(_state(None), retriever=_Retriever([_hit("31 CFR 1010.430", 0.5)]))
    assert len(out["evidence"]) == 1 and out["regime_dropped"] == 0


class _LLM:
    model_id = "fake"

    def __init__(self, reply="x"):
        self.reply, self.ungrounded, self.summarized = reply, 0, []

    def summarize(self, query, intent_description, evidence):
        self.summarized.append(intent_description)
        return self.reply

    def respond_ungrounded(self, q):
        self.ungrounded += 1
        return "llm reply"


_INTENT = {"description": "d", "confidence": 0.1, "intent": "sox_internal_controls", "has_signal": True}


def test_named_regime_with_only_other_regime_hits_gets_the_static_not_covered_reply():
    llm = _LLM()
    st = {"query": "SOX audit workpaper retention", "intent": _INTENT, "regime": "sox", "regime_dropped": 3, "trace": []}
    out = escalate_node(st, llm=llm)
    assert llm.ungrounded == 0 and out["answer"] == not_covered_reply("sox")
    assert "SOX" in out["answer"] and "31 CFR" not in out["answer"] and "knowledge base" in out["answer"]


def test_named_regime_with_no_dropped_hits_still_uses_the_ungrounded_llm_path():
    llm = _LLM()
    st = {"query": "SAR for wire", "intent": _INTENT, "regime": "bsa", "regime_dropped": 0, "trace": []}
    assert escalate_node(st, llm=llm)["answer"] == "llm reply" and llm.ungrounded == 1


def test_summarizer_strips_an_invented_citation_but_keeps_retrieved_ones():
    llm = _LLM("Management must assess ICFR under 17 CFR 240.13a-15. Retention is covered by 17 CFR Part 250 too.")
    st = {"query": "SOX 404", "intent": _INTENT, "regime": "sox", "trace": [],
          "evidence": [{"source_id": "17 CFR 240.13a-15", "title": "t", "text": "x", "score": 0.6}],
          "verification": {"grounded": True, "citations": ["17 CFR 240.13a-15"]}}
    ans = summarizer_node(st, llm=llm)["answer"]
    assert "13a-15" in ans and "Part 250" not in ans


@pytest.mark.parametrize("answer,expected", [
    ("Retained five years per 31 CFR 1010.430(d). Other text.", "Retained five years per 31 CFR 1010.430(d). Other text."),
    ("Per 17 CFR Part 250 you must. Real point.", "Real point."),
    ("See 45 CFR Part 164 generally.", "See 45 CFR Part 164 generally."),  # Part named and a 164.x section was retrieved
    ("Under 17 CFR 240.13a-14(b) officers certify.", "Under 17 CFR 240.13a-14(b) officers certify."),
    ("Under 17 CFR 240.13a-15 officers certify. Fine.", "Fine."),  # same Part, different section: not retrieved
])
def test_strip_unretrieved_citations(answer, expected):
    assert strip_unretrieved_citations(answer, ["31 CFR 1010.430", "45 CFR 164.404", "17 CFR 240.13a-14"]) == expected


def test_strip_removes_only_the_offending_sentence():
    out = strip_unretrieved_citations("Good point 17 CFR 240.13a-15 holds. Bad one 17 CFR 250.1 holds. Last.", ["17 CFR 240.13a-15"])
    assert out == "Good point 17 CFR 240.13a-15 holds. Last."


def test_strip_never_empties_or_raises_and_trusts_sections_the_hints_named():
    only_bad = "Per 17 CFR Part 250 you must."
    assert strip_unretrieved_citations(only_bad, ["17 CFR 240.13a-15"]) == only_bad  # would be empty: unchanged
    named_by_hint = "Sharing is allowed under 31 CFR 1010.540 for institutions."
    assert strip_unretrieved_citations(named_by_hint, ["31 CFR 1020.320"], "see 31 CFR 1010.540 safe harbor") == named_by_hint
    assert strip_unretrieved_citations("", []) == "" and strip_unretrieved_citations(None, None) is None


def test_regime_note_only_when_one_regime_named_and_has_no_example_that_primes_a_topic():
    assert regime_note("how long are SOX audit workpapers kept") and "17 CFR" in regime_note("how long are SOX audit workpapers kept")
    assert regime_note("how long do we keep them") == ""
    assert "Clarification: The question is about SOX" in answer_hints("SOX audit workpapers", "x", [])


def test_statute_alias_maps_404_to_the_implementing_rule_and_302_to_certifications():
    search, note = statute_alias("explain the SOX section 404 requirement")
    assert "internal control over financial reporting" in search and "229.308" in note
    assert "do not describe them as Section 404" in note
    assert "Section 302" in note
    search, note = statute_alias("what does SOX 302 require")
    assert "certification" in search and "240.13a-14" in note
    assert statute_alias("404 error in our HIPAA portal") is None  # not a SOX query
    assert statute_alias("hello") is None


def test_alias_notes_cite_only_sections_that_exist_in_the_kb():
    import re

    for _, _, _, note in __import__("regime_scope").STATUTE_ALIASES:
        for cite in re.findall(r"17 CFR (\d+\.[\w-]+)", note):
            assert f"17 CFR {cite}" in KB_TEXT, cite


def test_planner_adds_the_implementing_rule_as_an_extra_query_for_a_named_statute_section():
    st = {"query": "explain the SOX section 404 requirement", "regime": "sox", "trace": [],
          "intent": {"intent": "sox_internal_controls", "has_signal": True, "description": "d", "confidence": 0.5}}
    plan = planner_node(st)["plan"]
    assert "internal control over financial reporting" in plan["extra_query"] and plan["top_k"] == 5


def test_hints_are_placed_after_the_excerpts_next_to_the_instruction():
    msg = build_user_message("q?", "Intent desc\nComputed amount check: X\n- fact", [{"source_id": "s", "title": "t", "text": "body"}])
    assert msg.index("Regulatory excerpts") < msg.index("body") < msg.index("System-verified facts") < msg.index("Computed amount check")
    assert "Detected intent: Intent desc\n" in msg and "Computed amount check" not in msg.split("Regulatory excerpts")[0]
    plain = build_user_message("q?", "Intent desc", [{"source_id": "s", "title": "t", "text": "body"}])
    assert "System-verified facts" not in plain


# --- duration grounding (GitHub #41) ---------------------------------------------------------------------

from claim_guards import ASKS_DURATION, durations, unsupported_durations
from agents import DURATION_NOT_STATED


def test_durations_normalise_words_digits_and_units():
    assert durations("kept for five years, 5-year review, 60 calendar days, one month") == {(5, "year"), (60, "day"), (1, "month")}
    assert durations("fiscal year; a year; 2024") == set()


def test_unsupported_duration_is_flagged_only_when_no_evidence_or_hint_states_it():
    ev = ["records shall be retained for 5 years"]
    assert unsupported_durations("retain them five years", ev) == set()
    assert unsupported_durations("retain them seven years", ev) == {(7, "year")}
    assert unsupported_durations("file within 30 days", ev, "a SAR is due no later than 30 calendar days") == set()
    assert unsupported_durations(None, None) == set()


@pytest.mark.parametrize("q,expected", [
    ("how long audit workpapers retained under SOX?", True),
    ("how many years must a bank keep records", True),
    ("what is the retention period", True),
    ("what does section 404 require", False),
])
def test_asks_duration(q, expected):
    assert bool(ASKS_DURATION.search(q)) is expected


def _grounded_state(query, evidence_text):
    return {"query": query, "intent": _INTENT, "regime": "sox", "trace": [],
            "evidence": [{"source_id": "17 CFR 240.13a-15", "title": "t", "text": evidence_text, "score": 0.6}],
            "verification": {"grounded": True, "citations": ["17 CFR 240.13a-15"]}}


def test_summarizer_replaces_an_invented_retention_period_with_an_honest_reply():
    st = _grounded_state("how long audit workpapers retained under SOX?", "controls and procedures for the fiscal year")
    out = summarizer_node(st, llm=_LLM("Workpapers must be retained for five years under 17 CFR 240.13a-15."))
    assert out["answer"] == DURATION_NOT_STATED and "five years" not in out["answer"]


def test_summarizer_keeps_a_period_the_excerpts_state_and_ignores_non_duration_questions():
    st = _grounded_state("how long must records be retained?", "records shall be retained for 5 years")
    assert "five years" in summarizer_node(st, llm=_LLM("Keep them five years (17 CFR 240.13a-15)."))["answer"]
    st = _grounded_state("what does it require?", "no periods here")
    assert "Five years" in summarizer_node(st, llm=_LLM("Five years apply (17 CFR 240.13a-15)."))["answer"]


def test_a_section_the_user_named_is_not_treated_as_an_invented_citation():
    st = {"query": "A coin dealer receives $8,000. Must it report under 31 CFR 1010.330?", "intent": _INTENT, "regime": None,
          "trace": [], "evidence": [{"source_id": "31 CFR 1010.311", "title": "t", "text": "x", "score": 0.6}],
          "verification": {"grounded": True, "citations": ["31 CFR 1010.311"]}}
    ans = summarizer_node(st, llm=_LLM("No, a coin dealer is outside 31 CFR 1010.311 and the 31 CFR 1010.330 duty is for non-banks."))["answer"]
    assert ans.startswith("No, a coin dealer") and "1010.330" in ans


def test_a_period_the_user_stated_is_not_treated_as_invented():
    # "over three days" echoed back in a "how many days to file" answer is the user's own figure
    st = _grounded_state("deposits over 3 days, how many days do we have to file?", "no periods in the excerpt")
    assert "3 days" in summarizer_node(st, llm=_LLM("The activity over 3 days is reportable (17 CFR 240.13a-15)."))["answer"]


def test_summarizer_appends_the_verified_threshold_when_the_answer_contradicts_it():
    st = {"query": "three cash deposits of $4,000 each. SAR minimum?", "intent": {**_INTENT, "intent": "sar_filing"}, "regime": "bsa",
          "trace": [], "evidence": [{"source_id": "31 CFR 1020.320", "title": "t", "text": "aggregates at least $5,000", "score": 0.7}],
          "verification": {"grounded": True, "citations": ["31 CFR 1020.320"]}}
    ans = summarizer_node(st, llm=_LLM("There is no specific dollar amount threshold for a SAR (31 CFR 1020.320)."))["answer"]
    assert "no specific dollar amount threshold" in ans and "Correction (checked against 31 CFR 1020.320)" in ans and "IS met" in ans


def test_regime_note_is_limited_to_the_narrowly_covered_regime():
    assert regime_note("how long are SOX audit workpapers kept")
    assert regime_note("when must a bank file a SAR") == "" and regime_note("HIPAA breach notification deadline") == ""


def test_summarizer_appends_a_missing_deadline_note():
    st = {"query": "deposits of $9,500, do we need a SAR and how many days to file", "intent": {**_INTENT, "intent": "sar_filing"},
          "regime": "bsa", "trace": [], "evidence": [{"source_id": "31 CFR 1020.320", "title": "t", "text": "x", "score": 0.7}],
          "verification": {"grounded": True, "citations": ["31 CFR 1020.320"]}}
    ans = summarizer_node(st, llm=_LLM("Yes, a SAR is warranted (31 CFR 1020.320)."))["answer"]
    assert "Deadline (checked against 31 CFR 1020.320)" in ans and "30 calendar days" in ans
