"""GitHub #15, schema version: the Planner may say a compliance question is about disclosing patient/member data in
response to legal process (`fact_kind` = "legal_process") after quoting the user's own words as `fact_evidence`, on
both the structured path and the default free-text path (' | legal_process | <quote>'). Code trusts it only when the
quote is in the user's message, then anchors the question to HIPAA (over a wrong label such as SAR filing) and adds the
45 CFR 164.512 search even when the regex cue does not match. The regex cue stays as the fallback. Free: fake LLMs,
no AWS, no network."""
import json
from types import SimpleNamespace

import pytest

from agents import (LEGAL_PROCESS_QUERY, ComplianceAgentGraph, classify_intent_node, legal_process_cue,
                    legal_process_kind, planner_node, security_rule_kind)
from orchestrator_agent import OrchestratorGraph
from orchestrator_prompts import LEGAL_PROCESS_DESC, PLANNER_SYSTEM_PROMPT
from planner_agent import _parse_plan_ex, _split_security_rule_tag
from structured_planner_prompts import STRUCTURED_PLANNER_SYSTEM_PROMPT
from subtask_schema import parse_structured_plan, validated_fact_kind

Q = "We were served legal papers in a malpractice suit asking for a patient's chart. What can we release?"  # cue misses
SAR = {"intent": "sar_filing", "has_signal": True, "description": "d", "confidence": 0.5}


class _Clf:
    def predict(self, q):
        return dict(SAR)


def _parse(**kw):
    subs, err = parse_structured_plan(json.dumps([{"agent": "compliance", "task": "t", **kw}]), ["compliance"])
    assert err is None
    return subs[0]


def test_cue_alone_misses_but_schema_kind_matches():
    assert legal_process_cue(Q) is False
    assert legal_process_kind({"query": Q, "fact_kind": "legal_process"}) is True


def test_parse_keeps_legal_process_kind_and_validation_checks_the_quote():
    s = _parse(fact_evidence="served legal papers", fact_kind="Legal_Process")
    assert s["fact_kind"] == "legal_process"
    assert validated_fact_kind(s, Q) == "legal_process"


@pytest.mark.parametrize("sub", [
    {"fact_kind": "legal_process", "fact_evidence": "received a subpoena yesterday"},  # quote not in user's words
    {"fact_kind": "legal_process", "fact_evidence": "  "},
    {"fact_kind": "legal_process", "fact_evidence": 5},
    {"fact_kind": "legal_process"},
    {"fact_kind": ["legal_process"], "fact_evidence": "served legal papers"},
    {"fact_kind": "legal-process", "fact_evidence": "served legal papers"},  # unknown enum value
])
def test_untrusted_or_malformed_field_gives_no_kind(sub):
    assert validated_fact_kind(sub, Q) is None


def test_malformed_field_in_a_plan_does_not_break_parsing():
    assert "fact_kind" not in _parse(fact_evidence=["x"], fact_kind={"a": 1})


def test_state_without_kind_or_with_other_kind_is_unchanged():
    for fk in (None, "", "retention", "security_rule", "bogus", 3):
        assert legal_process_kind({"query": Q, "fact_kind": fk}) is False
    assert legal_process_kind({"query": Q}) is False
    assert legal_process_kind(None) is False
    assert legal_process_kind({}) is False


def test_one_kind_per_question():
    st = {"query": Q, "fact_kind": "legal_process"}
    assert legal_process_kind(st) and not security_rule_kind(st)
    st = {"query": Q, "fact_kind": "security_rule"}
    assert security_rule_kind(st) and not legal_process_kind(st)


@pytest.mark.parametrize("q", [
    "Does SOX let our auditors see patient billing records under a court order?",  # another regime named
    "A subpoena for patient records and a FinCEN SAR request arrived under the BSA",  # two regimes: split, not anchored
    "How does FDA Part 11 treat a court order for our patient trial records?",
])
def test_other_named_regime_blocks_the_schema_kind(q):
    assert legal_process_kind({"query": q, "fact_kind": "legal_process"}) is False


@pytest.mark.parametrize("q", [
    "A grand jury subpoena asked our bank for a customer's account records.",
    "FinCEN sent us a subpoena for a customer's wire transfers.",
    "A court order directs our broker-dealer to produce a client's trading records.",
    "An external auditor demanded documents under a court order.",
])
def test_mis_tag_veto_bank_or_audit_wording_without_a_health_word(q):
    assert legal_process_kind({"query": q, "fact_kind": "legal_process"}) is False


def test_veto_does_not_fire_when_a_health_word_is_present():
    q = "A subpoena asks our health plan for a customer's claims, can we comply?"
    assert legal_process_kind({"query": q, "fact_kind": "legal_process"}) is True


def test_schema_kind_overrides_the_wrong_classifier_label_only_when_tagged():
    out = classify_intent_node({"query": Q, "trace": [], "fact_kind": "legal_process"}, intent_clf=_Clf())
    assert out["intent"]["intent"] == "hipaa_privacy_security" and out["regime"] == "hipaa"
    base = classify_intent_node({"query": Q, "trace": []}, intent_clf=_Clf())
    assert base["intent"]["intent"] == "sar_filing" and base["regime"] is None


def test_regime_override_not_applied_when_another_regime_is_named():
    q = "Under the BSA, a subpoena asks us for a patient's SAR file"
    out = classify_intent_node({"query": q, "trace": [], "fact_kind": "legal_process"}, intent_clf=_Clf())
    assert out["regime"] != "hipaa"


def test_planner_adds_the_164_512_search_for_schema_kind_without_cue():
    state = {"query": Q, "trace": [], "fact_kind": "legal_process"}
    state.update(classify_intent_node(state, intent_clf=_Clf()))
    plan = planner_node(state)["plan"]
    assert plan["extra_query"] == LEGAL_PROCESS_QUERY and plan["top_k"] == 5
    plain = {"query": Q, "trace": []}
    plain.update(classify_intent_node(plain, intent_clf=_Clf()))
    assert planner_node(plain)["plan"]["extra_query"] == ""


def test_regex_cue_is_still_the_fallback_when_the_field_is_absent():
    q = "A subpoena arrived asking for a patient's treatment records."
    state = {"query": q, "trace": []}
    state.update(classify_intent_node(state, intent_clf=_Clf()))  # sar_filing label, no regime: cue alone is gated
    assert planner_node(state)["plan"]["extra_query"] == ""
    state = {"query": q, "trace": [], "intent": {**SAR, "intent": "hipaa_privacy_security"}}
    assert planner_node(state)["plan"]["extra_query"] == LEGAL_PROCESS_QUERY


def test_planner_ignores_the_kind_for_a_bank_question():
    q = "A grand jury subpoena asked our bank for a customer's account records."
    state = {"query": q, "trace": [], "fact_kind": "legal_process",
             "intent": {"intent": "recordkeeping", "has_signal": True, "description": "d", "confidence": 0.5}}
    assert planner_node(state)["plan"]["extra_query"] == ""


def test_handle_accepts_the_new_value_without_raising(monkeypatch):
    seen = {}

    class _App:
        def invoke(self, init, config=None):
            seen.update(init)
            return {"answer": "ok", "trace": []}

    g = ComplianceAgentGraph.__new__(ComplianceAgentGraph)
    g.app, g.langfuse_handler = _App(), None
    g.handle(Q, fact_kind="legal_process")
    assert seen["fact_kind"] == "legal_process"
    seen.clear()
    g.handle(Q, fact_kind="made_up")
    assert "fact_kind" not in seen


# ---- default (free-text) planner path ----

def test_free_text_tag_is_split_off_the_task_and_kept_as_typed_fields():
    subs, _ = _parse_plan_ex("compliance: respond to a subpoena | legal_process | a subpoena", ["compliance"], "x")
    assert subs == [{"agent": "compliance", "task": "respond to a subpoena",
                     "fact_kind": "legal_process", "fact_evidence": "a subpoena"}]


@pytest.mark.parametrize("task", ["task | legal_process", "task | legal_process |", "x | legal_process |   ", "a | b", ""])
def test_free_text_partial_or_missing_quote_is_left_alone(task):
    assert _split_security_rule_tag(task) == (task, {})


def test_free_text_tag_is_only_read_on_compliance_lines():
    subs, _ = _parse_plan_ex("research: look up subpoenas | legal_process | subpoenas", ["compliance", "research"], "x")
    assert subs == [{"agent": "research", "task": "look up subpoenas | legal_process | subpoenas"}]


class _Chat:
    model_id = "fake"

    def __init__(self, plan):
        self.plan, self.n = plan, 0

    def chat(self, system_prompt, user_message):
        self.n += 1
        return self.plan if self.n == 1 else "VALID"


class _Rec:
    def __init__(self):
        self.kinds = []

    def handle(self, query, fact_kind=None):
        self.kinds.append(fact_kind)
        return SimpleNamespace(answer="ok", trace=[])


def _dispatch(plan, user):
    rec = _Rec()
    OrchestratorGraph(llm=_Chat(plan), agents={"compliance": rec}).handle(user)
    return rec.kinds


def test_default_planner_tag_reaches_the_agent_only_when_the_quote_is_in_the_users_words(monkeypatch):
    monkeypatch.delenv("USE_STRUCTURED_PLAN", raising=False)
    user = "we were served legal papers for a patient's chart"
    assert _dispatch("compliance: served papers | legal_process | served legal papers", user) == ["legal_process"]
    assert _dispatch("compliance: served papers | legal_process | invented words here", user) == [None]
    assert _dispatch("compliance: served papers", user) == [None]


def test_both_prompts_carry_the_same_description_of_the_tag():
    assert "| legal_process |" in PLANNER_SYSTEM_PROMPT and LEGAL_PROCESS_DESC in PLANNER_SYSTEM_PROMPT
    assert LEGAL_PROCESS_DESC in STRUCTURED_PLANNER_SYSTEM_PROMPT
    p = STRUCTURED_PLANNER_SYSTEM_PROMPT
    assert p.index('"fact_evidence"') < p.index('"legal_process"') < p.index('"entity_ref"')
    assert "NOT a police" in LEGAL_PROCESS_DESC and "NOT a bank or AML" in LEGAL_PROCESS_DESC
