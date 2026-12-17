"""GitHub #53: mixed-regime questions, "HHS immediately", CTR/retention citations.
Hand-built state, fake retrievers and fake LLMs: no AWS, no network."""
import json
from pathlib import Path

import pytest

from agents import classify_intent_node, planner_node, retriever_node, summarizer_node
from answer_hints import answer_hints
from classifier import IntentClassifier
from regime_scope import BREACH_Q, breach_cue, drop_breach_notice_hits, mixed_note, mixed_regimes, mixed_sub_queries
from threshold_facts import (
    CTR_DEADLINE_QUERY,
    RETENTION_FACTS,
    RETENTION_QUERY,
    bsa_extra_query,
    CTR_THRESHOLD_QUERY,
    breach_size_note,
    cash_over_ctr,
    deadline_facts,
    fix_hhs_immediately,
    fix_misattributed_deadlines,
    missing_deadline_notes,
    strip_contradicted_sentences,
)

KB_TEXT = {c["id"]: c["text"] for c in json.loads((Path(__file__).resolve().parent.parent / "data" / "kb.json").read_text())}

MIXED = "We had a breach affecting 700 patient records and also took $12,000 in cash deposits from one customer. What do we need to do?"


# --- mixed-regime detection and retrieval ---------------------------------------------------------------------
@pytest.mark.parametrize("q,expected", [
    (MIXED, ["hipaa", "bsa"]),
    ("700-record breach plus $12,000 cash deposits", ["hipaa", "bsa"]),
    ("HIPAA breach and a SAR for a suspicious wire", ["hipaa", "bsa"]),
    ("When must a bank file a CTR?", []),
    ("A breach affected 800 patients; when must HHS be notified?", []),
    ("What safeguards does HIPAA require for PHI?", []),
    ("Do FDA Part 11 records need an audit trail?", []),
    ("", []),
    (None, []),
])
def test_mixed_regimes(q, expected):
    assert mixed_regimes(q) == expected


def test_mixed_sub_queries_one_standalone_search_per_regime_restricted_to_its_title():
    subs = mixed_sub_queries(MIXED)
    assert {p for _, p, _ in subs} == {"45 CFR", "31 CFR"}
    assert "breach" in subs[0][0] and "currency transaction report" in subs[1][0]
    assert mixed_sub_queries("When must a bank file a CTR?") == []
    assert "spans HIPAA and BSA/AML" in mixed_note(MIXED) and mixed_note("When must a bank file a CTR?") == ""


def test_classify_node_does_not_anchor_a_two_regime_question():
    out = classify_intent_node({"query": "HIPAA breach plus $12,000 cash deposits", "trace": []}, intent_clf=IntentClassifier())
    assert out["regime"] is None


def test_planner_adds_sub_queries_and_structuring_search_for_repeated_cash():
    q = "A 300-patient PHI breach and an employee made five cash deposits of $9,000 each in one week"
    state = {"query": q, "intent": {"intent": "hipaa_privacy_security", "has_signal": True, "description": "d", "confidence": 0.5}, "trace": []}
    subs = planner_node(state)["plan"]["sub_queries"]
    assert any("structure" in s[0] for s in subs)
    single = {"query": "when must a bank file a CTR", "intent": {"intent": "ctr_filing", "has_signal": True, "description": "d", "confidence": 0.5}, "trace": []}
    assert planner_node(single)["plan"]["sub_queries"] == []


class _ByPrefix:
    """Returns hits from both titles for every query, so the per-regime filter has to do the work."""

    def __init__(self):
        self.calls = []

    def search(self, query, top_k=3, prefer=(), demote=()):
        self.calls.append((query, prefer))
        hits = [("45 CFR 164.408", .9), ("31 CFR 1010.311", .8), ("45 CFR 164.404", .7), ("31 CFR 1010.330", .6), ("31 CFR 1020.310", .5)]
        return [{"chunk_id": s, "source_id": s, "title": "t", "text": "x", "score": sc} for s, sc in hits][:top_k]


def test_retriever_node_fills_slots_from_each_regime():
    ret = _ByPrefix()
    plan = {"retrieval_query": "q", "top_k": 3, "prefer": (), "demote": (), "extra_query": "", "sub_queries": mixed_sub_queries(MIXED)}
    out = retriever_node({"query": MIXED, "plan": plan, "trace": []}, retriever=ret)
    ids = [h["source_id"] for h in out["evidence"]]
    assert any(i.startswith("45 CFR") for i in ids) and any(i.startswith("31 CFR") for i in ids)
    assert len(ids) == len(set(ids))


def test_retriever_node_multi_regime_embedding_outage_gives_no_evidence():
    from bedrock_embeddings import BedrockEmbeddingUnavailable

    class _Down:
        def search(self, *a, **k):
            raise BedrockEmbeddingUnavailable("down")

    plan = {"retrieval_query": "q", "top_k": 3, "extra_query": "", "sub_queries": mixed_sub_queries(MIXED)}
    assert retriever_node({"query": MIXED, "plan": plan, "trace": []}, retriever=_Down())["evidence"] == []


def test_mixed_hints_cover_both_regimes():
    ids = ["45 CFR 164.404", "45 CFR 164.408", "31 CFR 1010.311"]
    hints = answer_hints(MIXED, "ctr_filing", ids)
    assert "contemporaneously" in hints and "IS met" in hints and "spans HIPAA and BSA/AML" in hints


# --- CTR deadline / retention retrieval and facts -------------------------------------------------------------
@pytest.mark.parametrize("q,expected", [
    ("How long do we have to file a currency transaction report after a $15,000 cash deposit?", CTR_DEADLINE_QUERY),
    ("What is the deadline for filing a CTR?", CTR_DEADLINE_QUERY),
    ("How long must a bank keep records of funds transfers?", RETENTION_QUERY),
    ("For how many years do banks have to keep BSA records?", RETENTION_QUERY),
    ("Must a bank keep records of a $3,000 funds transfer under 31 CFR 1020.410?", ""),  # no period asked
    ("How long must a hospital retain patient records?", ""),
    # GitHub #113: retention wording without the word "records"
    ("How long do we have to hold onto the paperwork for a wire we sent for a customer?", RETENTION_QUERY),
    ("How many years must a financial institution preserve its Bank Secrecy Act documentation?", RETENTION_QUERY),
    ("How many years of documents did the audit cover?", ""),  # a record noun alone, no keep verb
    ("How long should we keep patient files?", ""),  # health context is not the BSA rule
    # GitHub #128: a CTR threshold ask searches 1010.311's wording standalone; deadline/retention asks keep theirs
    ("Look up the CTR threshold and summarize it", CTR_THRESHOLD_QUERY),
    ("what dollar amount triggers a currency transaction report", CTR_THRESHOLD_QUERY),
    ("what is the CTR filing deadline", CTR_DEADLINE_QUERY),
    ("how long do we keep the CTR threshold records", RETENTION_QUERY),
    ("what is the SAR threshold", ""),  # no CTR wording
    ("", ""),
    (None, ""),
])
def test_bsa_extra_query(q, expected):
    assert bsa_extra_query(q) == expected


# GitHub #113 (schema redo): the Planner's validated `retention` fact kind triggers the search without any keyword cue
@pytest.mark.parametrize("q", [
    "How long do banks need to hang onto cashier's check purchase logs?",  # no cue the keyword list knows
    "What is the minimum time we must retain wire transfer slips under the Bank Secrecy Act?",
    "When can we shred what we filed on a wire we sent for a customer? How long do we have to keep it?",
])
def test_bsa_extra_query_runs_for_the_validated_retention_kind(q):
    assert bsa_extra_query(q) == ""  # the keyword backstop misses these
    assert bsa_extra_query(q, None, "retention") == RETENTION_QUERY


@pytest.mark.parametrize("q,kind,expected", [
    ("How long should we keep patient files?", "retention", ""),  # health is not the BSA rule
    ("How long do we keep the electronic signature logs?", "retention", ""),  # FDA
    ("How long do we have to file a currency transaction report?", "deadline", CTR_DEADLINE_QUERY),
    ("How long do we have to file a currency transaction report?", "security_rule", CTR_DEADLINE_QUERY),
    ("How many years of experience should a BSA officer have?", "deadline", ""),
])
def test_bsa_extra_query_other_kinds_and_non_bsa_retention_are_unchanged(q, kind, expected):
    assert bsa_extra_query(q, None, kind) == expected


def test_planner_searches_the_deadline_text_standalone_for_a_bsa_intent():
    q = "How long do we have to file a currency transaction report after a $15,000 cash deposit?"
    state = {"query": q, "intent": {"intent": "ctr_filing", "has_signal": True, "description": "d", "confidence": 0.5}, "trace": []}
    plan = planner_node(state)["plan"]
    assert plan["extra_query"] == CTR_DEADLINE_QUERY and plan["top_k"] == 5


def test_retention_fact_is_verbatim_in_the_kb_and_only_emitted_when_retrieved():
    fact = RETENTION_FACTS[0]
    assert fact.quote in KB_TEXT[fact.section]
    q = "How long must a bank keep records of funds transfers?"
    assert any("1010.430(d)" in s for s in deadline_facts(q, ["31 CFR 1010.430"]))
    assert deadline_facts(q, ["31 CFR 1020.410"]) == []
    assert deadline_facts("How long must a hospital keep patient records?", ["31 CFR 1010.430"]) == []


def test_missing_deadline_notes_adds_the_five_year_retention_when_the_answer_omits_it():
    q = "How long must a bank keep records of funds transfers?"
    assert missing_deadline_notes("They must keep them.", q, ["31 CFR 1010.430"])
    assert missing_deadline_notes("Keep them five years.", q, ["31 CFR 1010.430"]) == []


# --- post-answer guards ---------------------------------------------------------------------------------------
def test_hhs_immediately_sentence_is_replaced_by_the_verified_rule():
    q = "800 patients were affected by a breach; when do we notify HHS?"
    ans = "Notify individuals within 60 days. You must notify HHS immediately. Also keep a log."
    out = fix_hhs_immediately(ans, q, ["45 CFR 164.408"])
    assert "immediately" not in out and "contemporaneously" in out
    assert out.startswith("Notify individuals within 60 days.") and out.endswith("Also keep a log.")
    assert "year" in fix_hhs_immediately("Tell HHS immediately.", "a breach of 120 patients", ["45 CFR 164.408"])


def test_hhs_immediately_untouched_without_the_section_or_the_claim():
    ans = "Notify HHS immediately."
    assert fix_hhs_immediately(ans, "breach", ["45 CFR 164.404"]) == ans
    ok = "Notify HHS contemporaneously. Individuals must not wait."
    assert fix_hhs_immediately(ok, "breach", ["45 CFR 164.408"]) == ok
    assert fix_hhs_immediately(None, "breach", None) is None


def _ev(sid):
    return {"source_id": sid, "title": "t", "text": KB_TEXT[sid], "score": 0.5}


def test_ctr_deadline_cited_to_the_obligation_section_is_pointed_at_the_deadline_section():
    ev = [_ev("31 CFR 1010.311"), _ev("31 CFR 1010.306")]
    out = fix_misattributed_deadlines("A CTR must be filed within 15 days (31 CFR 1010.311). Keep a copy.", ev)
    assert "31 CFR 1010.306" in out and "1010.311" not in out and out.endswith("Keep a copy.")


def test_deadline_citation_left_alone_when_correct_already_cited_or_section_not_retrieved():
    ev = [_ev("31 CFR 1010.311"), _ev("31 CFR 1010.306")]
    both = "A CTR is due in 15 days (31 CFR 1010.311 and 31 CFR 1010.306(a)(1))."
    assert fix_misattributed_deadlines(both, ev) == both
    only311 = "A CTR is due in 15 days (31 CFR 1010.311)."
    assert fix_misattributed_deadlines(only311, [_ev("31 CFR 1010.311")]) == only311  # 1010.306 never retrieved
    other = "A bank must keep it 15 days (31 CFR 1010.311)."  # not about a CTR
    assert fix_misattributed_deadlines(other, ev) == other
    assert fix_misattributed_deadlines(None, None) == ""


def test_contradicted_sentences_are_dropped_only_when_every_amount_meets_the_threshold():
    q = "A suspicious transaction of exactly $5,000: does that meet the SAR dollar threshold?"
    ids = ["31 CFR 1020.320"]
    ans = "Exactly $5,000 does not meet the SAR threshold. A SAR needs at least $5,000 in funds."
    assert strip_contradicted_sentences(ans, q, ids) == "A SAR needs at least $5,000 in funds."
    mixed_q = "A $4,000 and a $6,000 suspicious transaction: does a SAR apply?"
    short = "The $4,000 deposit alone does not meet the $5,000 SAR minimum."
    assert strip_contradicted_sentences(short, mixed_q, ids) == short
    only = "Exactly $5,000 does not meet the SAR threshold."
    assert strip_contradicted_sentences(only, q, ids) == only  # never empties the answer
    prep = "Yes, records are required under 31 CFR 1020.410 for $3,000 funds transfers."
    assert strip_contradicted_sentences(prep, "Must a bank keep records of a $3,000 funds transfer under 1020.410?", ["31 CFR 1020.410"]) == prep


class _LLM:
    model_id = "fake"

    def __init__(self, text):
        self.text = text

    def summarize(self, query, intent_description, evidence):
        return self.text


def test_summarizer_node_applies_the_hhs_and_ctr_citation_fixes():
    ev = [_ev("45 CFR 164.408"), _ev("45 CFR 164.404")]
    state = {
        "query": "A breach hit 800 patients. When must we tell HHS?",
        "intent": {"intent": "hipaa_privacy_security", "description": "d", "confidence": 0.5, "has_signal": True},
        "evidence": ev,
        "verification": {"grounded": True, "citations": ["45 CFR 164.408", "45 CFR 164.404"]},
        "trace": [],
    }
    out = summarizer_node(state, llm=_LLM("Individuals get notice in 60 days (45 CFR 164.404). Tell HHS immediately (45 CFR 164.408)."))
    assert "immediately" not in out["answer"].split("Citations:")[0].split("Deadline")[0]
    ctr = [_ev("31 CFR 1010.311"), _ev("31 CFR 1010.306")]
    state2 = {
        "query": "How long to file a CTR?",
        "intent": {"intent": "ctr_filing", "description": "d", "confidence": 0.5, "has_signal": True},
        "evidence": ctr,
        "verification": {"grounded": True, "citations": ["31 CFR 1010.311", "31 CFR 1010.306"]},
        "trace": [],
    }
    out2 = summarizer_node(state2, llm=_LLM("A CTR is due within 15 days (31 CFR 1010.311)."))
    assert "1010.306" in out2["answer"] and "(31 CFR 1010.311)" not in out2["answer"]


# --- breach worded without the word "breach"; HHS notice always retrieved (follow-up on #53) ---------------------
@pytest.mark.parametrize("q,expected", [
    ("Someone stole an unencrypted laptop holding 520 patients' health records. Who must we notify?", True),
    ("Our EHR vendor was hit by ransomware", True),
    ("A nurse emailed patient charts to the wrong person", True),
    ("A hospital had a breach of 900 patients' records. Who do we have to tell?", True),
    ("We lost a laptop with patient data", True),
    ("The vendor is in breach of contract over patient billing", False),
    ("A customer deposited $12,000 cash", False),
    ("What safeguards does HIPAA require for PHI?", False),
    ("", False),
    (None, False),
])
def test_breach_cue(q, expected):
    assert breach_cue(q) is expected


def test_mixed_breach_half_uses_breach_search_even_without_the_word_breach():
    q = "Our bank also handles patient billing. A customer deposited $12,000 cash and separately we had a lost laptop with patient data."
    assert mixed_regimes(q) == ["hipaa", "bsa"]
    subs = mixed_sub_queries(q)
    assert (BREACH_Q, "45 CFR", 3) in subs
    assert any(text == CTR_DEADLINE_QUERY and prefix == "31 CFR" for text, prefix, _ in subs)  # the 15 days (1010.306)


def test_planner_single_regime_breach_adds_breach_extra_search():
    q = "A hospital had a breach of 900 patients' records. Who do we have to tell and by when?"
    state = {"query": q, "intent": {"intent": "hipaa_privacy_security", "has_signal": True, "description": "d", "confidence": 0.5}, "trace": []}
    assert planner_node(state)["plan"]["extra_query"] == BREACH_Q
    state["query"] = "Who can see a patient's record?"
    assert planner_node(state)["plan"]["extra_query"] == ""


def test_breach_facts_apply_to_an_incident_without_the_word_breach():
    q = "Someone stole an unencrypted laptop holding 520 patients' health records. Who must we notify and by when?"
    ids = ["45 CFR 164.404", "45 CFR 164.408", "45 CFR 164.406"]
    facts = " ".join(deadline_facts(q, ids))
    assert "60 calendar days" in facts and "contemporaneously" in facts
    assert "media outlets" in breach_size_note(q, ids)
    assert "media" not in breach_size_note(q, ["45 CFR 164.408"])


def test_ctr_deadline_fact_for_cash_over_10000_without_a_deadline_cue():
    q = "A customer deposited $25,000 in cash. What must we do?"
    assert cash_over_ctr(q)
    assert not cash_over_ctr("A customer deposited $9,000 in cash.")
    assert not cash_over_ctr("A customer deposited a $25,000 check.")
    assert any("15 days" in s for s in deadline_facts(q, ["31 CFR 1010.306"]))
    assert not deadline_facts(q, ["31 CFR 1010.311"])
    assert "15 days" in " ".join(missing_deadline_notes("You must file a CTR.", q, ["31 CFR 1010.306"]))


# --- "breach" in the legal sense must not trigger breach notification (follow-up on #53) -----------------------
_LEGAL_BREACH_NEGATIVES = [
    "We signed a breach of contract notice with a vendor; what does HIPAA say about minimum necessary?",
    "Our vendor is in breach of fiduciary duty; does HIPAA limit what patient information we disclose to them?",
    "There was a breach of the agreement with our business associate; what must the BAA contain under HIPAA?",
    "If a business associate is in breach of the BAA, what must the covered entity do about the contract?",
    "A breach of trust claim was filed against our hospital's board; do patient privacy rules limit what we disclose?",
    "A breach of warranty claim came from our EHR vendor; what does HIPAA say about the business associate contract?",
    "The vendor breached our agreement; what does HIPAA say about business associate contracts?",
    "What is the minimum necessary standard under HIPAA?",
    "What must a HIPAA authorization form contain?",
]
_BREACH_POSITIVES = [
    "A staff laptop with patient data was stolen from a car; what do we have to do?",
    "Ransomware hit our hospital's EHR system; who must we notify and by when?",
    "An employee emailed PHI to the wrong recipient; do we have to report it?",
    "We had a breach affecting 900 patients; who do we have to notify?",
    "A breach affecting 499 patients was discovered; when is HHS notified?",
    "We lost an unencrypted drive with patient records; what are our obligations?",
    "What are the notification requirements for a breach of unsecured PHI?",
    "Our vendor is in breach of contract and a laptop with patient records was stolen; who must we notify?",
]
_NOTICE_IDS = ["45 CFR 164.404", "45 CFR 164.408", "45 CFR 164.406", "45 CFR 164.410"]


@pytest.mark.parametrize("q", _LEGAL_BREACH_NEGATIVES)
def test_legal_sense_breach_does_not_trigger_cue_or_facts(q):
    assert breach_cue(q) is False
    assert not deadline_facts(q, _NOTICE_IDS)
    state = {"query": q, "intent": {"intent": "hipaa_privacy_security", "has_signal": True, "description": "d", "confidence": 0.5}, "trace": []}
    assert planner_node(state)["plan"]["extra_query"] == ""


@pytest.mark.parametrize("q", _BREACH_POSITIVES)
def test_real_incident_still_triggers_cue_and_facts(q):
    assert breach_cue(q) is True
    assert deadline_facts(q, _NOTICE_IDS)


def test_breach_notice_hits_dropped_only_for_legal_sense_breach():
    hits = [{"source_id": s} for s in ["45 CFR 164.502"] + _NOTICE_IDS]
    assert [h["source_id"] for h in drop_breach_notice_hits(_LEGAL_BREACH_NEGATIVES[0], hits)] == ["45 CFR 164.502"]
    for q in _BREACH_POSITIVES + ["What is the minimum necessary standard?", "", None]:
        assert drop_breach_notice_hits(q, hits) == hits


def test_retriever_node_drops_breach_notice_sections_for_a_breach_of_contract_question():
    q = _LEGAL_BREACH_NEGATIVES[0]
    plan = {"retrieval_query": q, "top_k": 3, "prefer": (), "demote": (), "extra_query": "", "sub_queries": []}
    out = retriever_node({"query": q, "plan": plan, "trace": []}, retriever=_ByPrefix())
    assert not [h for h in out["evidence"] if h["source_id"] in ("45 CFR 164.404", "45 CFR 164.408")]
    incident = "A laptop with patient data was stolen; who do we tell?"
    plan["retrieval_query"] = incident
    out = retriever_node({"query": incident, "plan": plan, "trace": []}, retriever=_ByPrefix())
    assert any(h["source_id"] == "45 CFR 164.408" for h in out["evidence"])


# --- residual gaps: cash-reporting wordings without "CTR", and breach facts when timing is not asked -------------
_CASH_DEADLINE_YES = [
    "A customer deposited $18,000 in cash. When must we report it?",
    "A customer brought in $25,000 in cash today. By when do we have to report it?",
    "We took a $12,500 cash deposit. How soon do we need to file the report?",
    "A customer deposited $15,000 in currency. What is the timeline for reporting it?",
    "A customer deposited $18,000 in cash. What do we have to do?",
    "A customer deposited $18,000 in cash and $5,000 by check. When must we report?",
]
_CASH_DEADLINE_NO = [
    "A customer deposited $8,000 in cash. When must we report it?",
    "A customer deposited $18,000 by check. When must we report it?",
    "A customer wired $50,000 into their account. By when must we report it?",
    "A customer paid $18,000 by check, not cash. When must we report it?",
    "What is the deadline for filing a suspicious activity report?",
]


def test_ctr_threshold_question_gets_the_threshold_search_not_the_deadline_one():
    q = "What is the CTR threshold for cash?"
    assert bsa_extra_query(q) == CTR_THRESHOLD_QUERY  # GitHub #128
    assert not any("15 days" in f for f in deadline_facts(q, ["31 CFR 1010.306"]))


@pytest.mark.parametrize("q", _CASH_DEADLINE_YES)
def test_cash_over_threshold_report_question_searches_for_the_15_day_text(q):
    assert bsa_extra_query(q) == CTR_DEADLINE_QUERY
    assert any("15 days" in f for f in deadline_facts(q, ["31 CFR 1010.306"]))


@pytest.mark.parametrize("q", _CASH_DEADLINE_NO)
def test_cash_deadline_search_does_not_fire_for_checks_wires_or_small_amounts(q):
    assert bsa_extra_query(q) == ""
    assert not any("15 days" in f for f in deadline_facts(q, ["31 CFR 1010.306"]))


_BIG_BREACH = [
    "Ransomware encrypted our hospital's patient database, about 700 patients. Who must be told?",
    "Hackers accessed the medical records of 1,200 patients. Who needs to know?",
    "A stolen laptop held PHI on 900 patients. What do we do?",
]


@pytest.mark.parametrize("q", _BIG_BREACH)
def test_big_breach_facts_state_60_days_and_hhs_at_the_same_time_without_a_timing_question(q):
    facts = " ".join(deadline_facts(q, _NOTICE_IDS))
    assert "60 calendar days" in facts and "contemporaneously" in facts
    notes = " ".join(missing_deadline_notes("You must notify the affected individuals and HHS.", q, _NOTICE_IDS))
    assert "60 calendar days" in notes and "contemporaneously" in notes
    ok = "Notify individuals within 60 days; HHS is told at the same time as the individuals."
    assert not missing_deadline_notes(ok, q, _NOTICE_IDS)


def test_small_breach_gets_60_days_but_not_the_same_time_rule():
    q = "Our hospital's EHR was hacked and 499 patients' records were exposed. Who must be told?"
    notes = " ".join(missing_deadline_notes("Tell the people affected.", q, _NOTICE_IDS))
    assert "60 calendar days" in notes and "fewer than 500" in " ".join(deadline_facts(q, _NOTICE_IDS))
    assert "contemporaneously" not in notes
