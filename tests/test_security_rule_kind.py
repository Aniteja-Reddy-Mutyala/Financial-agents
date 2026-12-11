"""GitHub #14, schema version: the structured Planner may say a compliance question is about PROTECTING electronic
health data (`fact_kind` = "security_rule") after quoting the user's own words as `fact_evidence`. Code trusts it only
when the quote is in the user's message and no other regime is named; it then anchors the question to HIPAA (over a
wrong classifier label such as FDA e-records) and adds the Security Rule searches even when the keyword cue does
not match. Free: fake LLMs / retriever, no AWS, no network."""
import json

import pytest

from agents import SECURITY_RULE_QUERIES, classify_intent_node, planner_node, security_rule_cue, security_rule_kind
from structured_planner_prompts import STRUCTURED_PLANNER_SYSTEM_PROMPT
from subtask_schema import parse_structured_plan, validated_fact_kind

Q = "safeguard electronic claims data against ransomware"  # no health word, cue does not match
FDA = {"intent": "fda_e_records", "has_signal": True, "description": "d", "confidence": 0.5}


class _Clf:
    def predict(self, q):
        return dict(FDA)


def _parse(**kw):
    subs, err = parse_structured_plan(json.dumps([{"agent": "compliance", "task": "t", **kw}]), ["compliance"])
    assert err is None
    return subs[0]


def test_cue_alone_does_not_match_but_schema_kind_does():
    assert security_rule_cue(Q) is False
    assert security_rule_kind({"query": Q, "fact_kind": "security_rule"}) is True


def test_parse_keeps_security_rule_kind_and_validation_checks_the_quote():
    s = _parse(fact_evidence="against ransomware", fact_kind="Security_Rule")
    assert s["fact_kind"] == "security_rule"
    assert validated_fact_kind(s, Q) == "security_rule"


@pytest.mark.parametrize("sub", [
    {"fact_kind": "security_rule", "fact_evidence": "protect patient servers from hackers"},  # quote not in user's words
    {"fact_kind": "security_rule", "fact_evidence": "  "},
    {"fact_kind": "security_rule", "fact_evidence": 5},
    {"fact_kind": "security_rule"},
    {"fact_kind": ["security_rule"], "fact_evidence": "against ransomware"},
    {"fact_kind": "security-rule", "fact_evidence": "against ransomware"},
])
def test_untrusted_or_malformed_field_gives_no_kind(sub):
    assert validated_fact_kind(sub, Q) is None


def test_malformed_field_in_a_plan_does_not_break_parsing():
    s = _parse(fact_evidence=["x"], fact_kind={"a": 1})
    assert "fact_kind" not in s


def test_state_without_kind_or_with_other_kind_is_unchanged():
    for fk in (None, "", "retention", "bogus", 3):
        assert security_rule_kind({"query": Q, "fact_kind": fk}) is False
    assert security_rule_kind({"query": Q}) is False
    assert security_rule_kind(None) is False
    assert security_rule_kind({}) is False


@pytest.mark.parametrize("q", [
    "How must a bank under BSA protect electronic customer records from ransomware?",
    "How does SOX require us to safeguard electronic records from hackers?",
    "What does FDA Part 11 say to protect electronic records from hackers?",
    "Protect ePHI and our SOX audit workpapers from ransomware",  # two regimes: split, not anchored
])
def test_other_named_regime_blocks_the_schema_kind(q):
    assert security_rule_kind({"query": q, "fact_kind": "security_rule"}) is False


def test_schema_kind_overrides_the_wrong_classifier_label():
    out = classify_intent_node({"query": Q, "trace": [], "fact_kind": "security_rule"}, intent_clf=_Clf())
    assert out["intent"]["intent"] == "hipaa_privacy_security" and out["regime"] == "hipaa"
    base = classify_intent_node({"query": Q, "trace": []}, intent_clf=_Clf())
    assert base["intent"]["intent"] == "fda_e_records" and base["regime"] is None  # no kind: untouched


def test_planner_adds_security_rule_searches_for_schema_kind_without_cue():
    state = {"query": Q, "trace": [], "fact_kind": "security_rule"}
    state.update(classify_intent_node(state, intent_clf=_Clf()))
    plan = planner_node(state)["plan"]
    assert plan["pillar_queries"] == SECURITY_RULE_QUERIES and plan["top_k"] == 5
    plain = {"query": Q, "trace": []}
    plain.update(classify_intent_node(plain, intent_clf=_Clf()))
    assert planner_node(plain)["plan"]["pillar_queries"] == ()


def test_planner_ignores_the_kind_for_a_bank_question():
    q = "How should a bank protect electronic customer records from hackers?"
    state = {"query": q, "trace": [], "fact_kind": "security_rule",
             "intent": {"intent": "recordkeeping", "has_signal": True, "description": "d", "confidence": 0.5}}
    assert planner_node(state)["plan"]["pillar_queries"] == ()  # intent is BSA, no regime named, cue off


def test_prompt_describes_security_rule_inside_the_fact_kind_field():
    p = STRUCTURED_PLANNER_SYSTEM_PROMPT
    assert '"security_rule"' in p and p.index('"fact_evidence"') < p.index('"security_rule"') < p.index('"entity_ref"')
