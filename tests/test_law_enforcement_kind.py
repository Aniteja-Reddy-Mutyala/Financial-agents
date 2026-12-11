"""GitHub #113: the Planner may say a compliance question is a police / sheriff / FBI request for patient data
(`fact_kind` = "law_enforcement", 45 CFR 164.512(f)) after quoting the user's own words as `fact_evidence`, on both the
structured path and the default free-text path (' | law_enforcement | <quote>'). Code trusts it only when the quote is
in the user's message, then anchors the question to HIPAA (over a BSA label picked because the user said "our records"
or "the police") and adds NO extra search. Free: fake LLMs, no AWS, no network."""
import json
from types import SimpleNamespace

import pytest

from agents import (ComplianceAgentGraph, classify_intent_node, law_enforcement_kind, legal_process_kind, planner_node,
                    security_rule_kind)
from orchestrator_agent import OrchestratorGraph
from orchestrator_prompts import LAW_ENFORCEMENT_DESC, LEGAL_PROCESS_DESC, PLANNER_SYSTEM_PROMPT
from planner_agent import _parse_plan_ex, _split_security_rule_tag, split_planner_suffix
from structured_planner_prompts import STRUCTURED_PLANNER_SYSTEM_PROMPT
from subtask_schema import FACT_KINDS, parse_structured_plan, validated_fact_kind

Q = "A sheriff's deputy is looking for a missing person and wants our records. What can we tell him?"
BSA = {"intent": "recordkeeping", "has_signal": True, "description": "BSA recordkeeping requirements", "confidence": 0.5}
QUOTE = "A sheriff's deputy is looking for a missing person"


class _Clf:
    def predict(self, q):
        return dict(BSA)


def _parse(**kw):
    subs, err = parse_structured_plan(json.dumps([{"agent": "compliance", "task": "t", **kw}]), ["compliance"])
    assert err is None
    return subs[0]


def test_new_kind_is_a_known_fact_kind_and_validation_checks_the_quote():
    assert "law_enforcement" in FACT_KINDS
    s = _parse(fact_evidence=QUOTE, fact_kind="Law_Enforcement")
    assert s["fact_kind"] == "law_enforcement" and validated_fact_kind(s, Q) == "law_enforcement"


@pytest.mark.parametrize("sub", [
    {"fact_kind": "law_enforcement", "fact_evidence": "a police officer is asking"},  # quote not in the user's words
    {"fact_kind": "law_enforcement", "fact_evidence": "  "},
    {"fact_kind": "law_enforcement", "fact_evidence": 5},
    {"fact_kind": "law_enforcement"},
    {"fact_kind": "law-enforcement", "fact_evidence": QUOTE},  # unknown enum value
])
def test_untrusted_or_malformed_field_gives_no_kind(sub):
    assert validated_fact_kind(sub, Q) is None


def test_kind_needs_the_state_field_and_is_exclusive():
    assert law_enforcement_kind({"query": Q, "fact_kind": "law_enforcement"}) is True
    for fk in (None, "", "legal_process", "retention", "security_rule", "bogus", 3):
        assert law_enforcement_kind({"query": Q, "fact_kind": fk}) is False
    assert law_enforcement_kind({"query": Q}) is False and law_enforcement_kind(None) is False and law_enforcement_kind({}) is False
    st = {"query": Q, "fact_kind": "law_enforcement"}
    assert not legal_process_kind(st) and not security_rule_kind(st)
    assert legal_process_kind({"query": Q, "fact_kind": "legal_process"}) and not law_enforcement_kind({"query": Q, "fact_kind": "legal_process"})


@pytest.mark.parametrize("q", [
    "Does SOX let our auditors see what the police asked for about a patient?",  # another regime named
    "The police want a patient's file and a FinCEN SAR request arrived under the BSA",  # two regimes
])
def test_other_named_regime_blocks_the_kind(q):
    assert law_enforcement_kind({"query": q, "fact_kind": "law_enforcement"}) is False


@pytest.mark.parametrize("q", [
    "FinCEN sent us a 314(a) request about a customer.",
    "A police detective asked our bank for a customer's wire transfers.",
    "An FBI agent wants our broker-dealer's client records.",
])
def test_mis_tag_veto_bank_or_audit_wording_without_a_health_word(q):
    assert law_enforcement_kind({"query": q, "fact_kind": "law_enforcement"}) is False


def test_veto_does_not_fire_when_a_health_word_is_present():
    q = "A police detective asked our hospital about a customer's treatment."
    assert law_enforcement_kind({"query": q, "fact_kind": "law_enforcement"}) is True


def test_kind_overrides_the_bsa_label_only_when_tagged():
    out = classify_intent_node({"query": Q, "trace": [], "fact_kind": "law_enforcement"}, intent_clf=_Clf())
    assert out["intent"]["intent"] == "hipaa_privacy_security" and out["regime"] == "hipaa"
    base = classify_intent_node({"query": Q, "trace": []}, intent_clf=_Clf())
    assert base["intent"]["intent"] == "recordkeeping" and base["regime"] is None


def test_regime_override_not_applied_when_another_regime_is_named():
    q = "Under the BSA, the police asked for a patient's SAR file"
    out = classify_intent_node({"query": q, "trace": [], "fact_kind": "law_enforcement"}, intent_clf=_Clf())
    assert out["regime"] != "hipaa"


def test_planner_node_anchors_to_hipaa_without_an_extra_search_or_bsa_padding():
    state = {"query": Q, "trace": [], "fact_kind": "law_enforcement"}
    state.update(classify_intent_node(state, intent_clf=_Clf()))
    plan = planner_node(state)["plan"]
    assert plan["extra_query"] == "" and plan["top_k"] == 3
    assert plan["prefer"] == ("45 CFR",) and "BSA" not in plan["retrieval_query"]
    plain = {"query": Q, "trace": []}
    plain.update(classify_intent_node(plain, intent_clf=_Clf()))
    assert "BSA recordkeeping" in planner_node(plain)["plan"]["retrieval_query"]


def test_handle_accepts_the_new_value_without_raising():
    seen = {}

    class _App:
        def invoke(self, init, config=None):
            seen.update(init)
            return {"answer": "ok", "trace": []}

    g = ComplianceAgentGraph.__new__(ComplianceAgentGraph)
    g.app, g.langfuse_handler = _App(), None
    g.handle(Q, fact_kind="law_enforcement")
    assert seen["fact_kind"] == "law_enforcement"


# ---- default (free-text) planner path ----

def test_free_text_tag_is_split_off_the_task_and_kept_as_typed_fields():
    subs, _ = _parse_plan_ex(f"compliance: what may we tell a deputy | law_enforcement | {QUOTE}", ["compliance"], Q)
    assert subs == [{"agent": "compliance", "task": "what may we tell a deputy",
                     "fact_kind": "law_enforcement", "fact_evidence": QUOTE}]


@pytest.mark.parametrize("task", ["task | law_enforcement", "task | law_enforcement |", "x | law_enforcement |   "])
def test_free_text_partial_or_missing_quote_is_left_alone(task):
    assert _split_security_rule_tag(task) == (task, {})


def test_one_fact_tag_per_line_the_later_real_quote_wins_and_none_is_no_tag():
    _, f = split_planner_suffix("t | legal_process | a subpoena | law_enforcement | a deputy")
    assert f == {"fact_kind": "law_enforcement", "fact_evidence": "a deputy"}
    assert split_planner_suffix("t | law_enforcement | a deputy | legal_process | none")[1] == {"fact_kind": "law_enforcement", "fact_evidence": "a deputy"}
    assert split_planner_suffix("t | law_enforcement | none")[1] == {}
    _, f = split_planner_suffix("t | law_enforcement | a deputy | context_quote | none | needs_context | no")
    assert f == {"fact_kind": "law_enforcement", "fact_evidence": "a deputy", "needs_context": "no", "context_evidence": "none"}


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
    assert _dispatch(f"compliance: deputy | law_enforcement | {QUOTE}", Q) == ["law_enforcement"]
    assert _dispatch("compliance: deputy | law_enforcement | invented words here", Q) == [None]
    assert _dispatch("compliance: deputy", Q) == [None]


def test_both_prompts_carry_the_same_description_of_the_tag():
    assert "| law_enforcement |" in PLANNER_SYSTEM_PROMPT and LAW_ENFORCEMENT_DESC in PLANNER_SYSTEM_PROMPT
    assert LAW_ENFORCEMENT_DESC in STRUCTURED_PLANNER_SYSTEM_PROMPT
    p = STRUCTURED_PLANNER_SYSTEM_PROMPT
    assert p.index('"fact_evidence"') < p.index('"law_enforcement"') < p.index('"entity_ref"')
    assert "NOT a bank or AML" in LAW_ENFORCEMENT_DESC and "legal_process" in LAW_ENFORCEMENT_DESC
    assert "law_enforcement" in LEGAL_PROCESS_DESC  # the legal_process tag points police-only requests here
