"""GitHub #61 / #64: a "how long do we keep X" question is about a retention PERIOD, not a deadline. Free, no LLM.

Cause: the deadline cue "how long" also matched retention wording, so a SAR retention question was handed (and
appended) the SAR 30-day filing deadline, and a breach retention question was handed the 60-day notification
deadlines and searched the breach-notification sections instead of the HIPAA record-keeping rule.
"""
import json
import re
from pathlib import Path

import pytest

from agents import planner_node
from regime_scope import BREACH_Q
from threshold_facts import (HIPAA_RETENTION_QUERY, RETENTION_FACTS, deadline_facts, hipaa_retention_query,
                             missing_deadline_notes, retention_question)

IDS = ["31 CFR 1020.320", "31 CFR 1010.430", "45 CFR 164.404", "45 CFR 164.408", "45 CFR 164.530"]
KB = {e["id"]: re.sub(r"\s+", " ", e["text"]) for e in json.loads((Path(__file__).resolve().parent.parent / "data" / "kb.json").read_text())}

RETENTION = [
    "how long do we keep the SAR records",
    "how long must a bank retain copies of Suspicious Activity Reports and their supporting documentation",
    "how long do we keep the HIPAA breach records for a stolen laptop with PHI of 300 patients",
    "How long must an organization retain HIPAA records documenting a breach of unsecured PHI",
    "How long must a covered entity retain HIPAA breach notification records (documentation of the breach) under 45 CFR 164.530(j)?",
    "how long do we keep SAR filing records",
]
DEADLINES = [
    "how long do we have to file a SAR",
    "what is the deadline to file a SAR",
    "how long do we have to notify patients of the breach",
    "A stolen laptop held PHI on 900 patients. Who do we tell and by when?",
]


@pytest.mark.parametrize("q", RETENTION)
def test_retention_question_is_detected(q):
    assert retention_question(q)


@pytest.mark.parametrize("q", DEADLINES + ["", None])
def test_deadline_question_is_not_a_retention_question(q):
    assert not retention_question(q)


@pytest.mark.parametrize("q", RETENTION)
def test_retention_question_gets_no_deadline_fact_or_note(q):
    facts = " ".join(deadline_facts(q, IDS))
    assert "30 calendar days" not in facts and "must notify" not in facts and "must file" not in facts
    notes = " ".join(missing_deadline_notes("Keep them for the required period.", q, IDS))
    assert "30 calendar days" not in notes and "must notify" not in notes and "must file" not in notes


def test_sar_retention_follow_up_does_not_append_the_sar_deadline_block_issue_64():
    q = "how long must a bank retain copies of Suspicious Activity Reports (SARs) under 31 CFR 1020.320"
    answer = "A bank keeps a copy of each SAR and its supporting documentation for five years (31 CFR 1020.320(d))."
    assert missing_deadline_notes(answer, q, ["31 CFR 1020.320"]) == []


def test_breach_retention_follow_up_states_six_years_not_the_breach_log_deadline_issue_61():
    q = "how long do we keep the records of a breach of 300 patients' PHI"
    facts = deadline_facts(q, IDS)
    assert len(facts) == 1 and "six years" in facts[0] and "164.530(j)(2)" in facts[0]
    # an answer that never states the period gets the verified one appended
    assert any("six years" in n for n in missing_deadline_notes("Keep a breach log.", q, IDS))
    assert missing_deadline_notes("Retain it for six years.", q, IDS) == []


@pytest.mark.parametrize("q", DEADLINES)
def test_real_deadline_questions_still_get_their_deadline_facts(q):
    assert deadline_facts(q, IDS)
    assert not any("six years" in f for f in deadline_facts(q, IDS))


def test_hipaa_retention_fact_quote_is_in_the_knowledge_base():
    fact = next(f for f in RETENTION_FACTS if f.concept == "hipaa_retention")
    assert fact.quote in KB[fact.section]


def test_hipaa_retention_extra_query_only_for_a_health_retention_question():
    assert hipaa_retention_query(RETENTION[2]) == HIPAA_RETENTION_QUERY
    assert hipaa_retention_query(RETENTION[0]) == ""  # bank SAR records: the BSA rule, not HIPAA
    assert hipaa_retention_query(DEADLINES[2]) == ""
    assert hipaa_retention_query(None) == ""


def _state(q, intent="hipaa_privacy_security"):
    return {"query": q, "intent": {"intent": intent, "has_signal": True, "description": "d", "confidence": 0.5}, "trace": []}


def test_planner_searches_the_hipaa_retention_rule_for_a_breach_retention_question_issue_61():
    plan = planner_node(_state(RETENTION[2]))["plan"]
    assert plan["extra_query"] == HIPAA_RETENTION_QUERY and plan["extra_query"] != BREACH_Q
    # a breach notification question keeps the breach search
    assert planner_node(_state("A hospital had a breach of 900 patients' records. Who do we have to tell and by when?"))["plan"]["extra_query"] == BREACH_Q
