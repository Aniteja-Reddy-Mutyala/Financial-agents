"""GitHub #14: the Planner's typed `context_evidence` + `needs_context` field. "IT" (technology) in "our health IT
systems" used to look like the pronoun "it", so the compliance agent asked for clarification. Code skips the clarify
route only for a validated "no"; a missing/invalid field keeps the unchanged regex check. Free: fake LLMs, no network."""
import json
from types import SimpleNamespace

import pytest

from agents import ComplianceAgentGraph, is_context_free_followup, route_after_classify
from orchestrator_agent import OrchestratorGraph
from orchestrator_prompts import NEEDS_CONTEXT_DESC, PLANNER_SYSTEM_PROMPT
from planner_agent import _parse_plan_ex, _split_context_tag
from structured_planner_prompts import STRUCTURED_PLANNER_SYSTEM_PROMPT
from subtask_schema import parse_structured_plan_ex, validated_needs_context

Q = "Do we need a risk analysis for our health IT systems?"
FU = "what does it require?"


# --- validation -------------------------------------------------------------
@pytest.mark.parametrize("sub,user,expected", [
    ({"needs_context": "no", "context_evidence": "none"}, Q, "no"),
    ({"needs_context": "NO", "context_evidence": ""}, Q, "no"),
    ({"needs_context": "yes", "context_evidence": "does it require"}, "what DOES  it require?", "yes"),
    ({"needs_context": "yes", "context_evidence": "that one"}, Q, None),  # quote not in the user's words
    ({"needs_context": "yes", "context_evidence": "none"}, FU, None),  # yes without a quote
    ({"needs_context": "no", "context_evidence": "it require"}, FU, None),  # no that still quotes a pronoun
    ({"needs_context": "maybe", "context_evidence": "none"}, Q, None),
    ({"needs_context": "no"}, Q, "no"),  # evidence missing = empty
    ({"context_evidence": "none"}, Q, None),
    ({}, Q, None),
])
def test_validated_needs_context(sub, user, expected):
    assert validated_needs_context(sub, user) == expected


@pytest.mark.parametrize("sub,user", [(None, Q), ("x", Q), ({"needs_context": ["no"]}, Q), ({"needs_context": "yes", "context_evidence": 5}, None)])
def test_validated_needs_context_never_raises(sub, user):
    assert validated_needs_context(sub, user) in (None, "yes", "no")


# --- free-text planner line ---------------------------------------------------
def test_free_text_suffix_is_split_into_typed_fields():
    subs, _ = _parse_plan_ex(f"compliance: risk analysis for health IT systems | context_quote | none | needs_context | no", ["compliance"], Q)
    assert subs == [{"agent": "compliance", "task": "risk analysis for health IT systems",
                     "needs_context": "no", "context_evidence": "none"}]


def test_both_suffixes_can_be_combined():
    line = "compliance: assess ePHI risks | security_rule | risk analysis | context_quote | none | needs_context | no"
    subs, _ = _parse_plan_ex(line, ["compliance"], Q)
    assert subs[0]["fact_kind"] == "security_rule" and subs[0]["needs_context"] == "no" and subs[0]["task"] == "assess ePHI risks"


def test_suffixes_in_the_other_order_also_work():
    line = "compliance: assess ePHI risks | context_quote | none | needs_context | no | security_rule | risk analysis"
    subs, _ = _parse_plan_ex(line, ["compliance"], Q)
    assert subs[0]["fact_kind"] == "security_rule" and subs[0]["needs_context"] == "no" and subs[0]["task"] == "assess ePHI risks"


@pytest.mark.parametrize("task", [
    "plain", "a | b", "t | context_quote | none", "t | context_quote | none | needs_context", "t | context_quote | none | needs_context | maybe",
    "t | other | none | needs_context | no", "", None,
])
def test_incomplete_suffix_is_left_alone(task):
    assert _split_context_tag(task) == (task, {})


def test_suffix_only_read_on_compliance_lines():
    subs, _ = _parse_plan_ex("research: x | context_quote | none | needs_context | no", ["compliance", "research"], "x")
    assert subs == [{"agent": "research", "task": "x | context_quote | none | needs_context | no"}]


# --- structured planner -------------------------------------------------------
def test_structured_fields_are_kept_on_compliance_and_malformed_ones_dropped():
    raw = json.dumps([
        {"agent": "compliance", "task": "t1", "context_evidence": "none", "needs_context": "no"},
        {"agent": "compliance", "task": "t2", "context_evidence": 7, "needs_context": "no"},
        {"agent": "compliance", "task": "t3", "needs_context": "perhaps", "context_evidence": "none"},
        {"agent": "compliance", "task": "t4"},
    ])
    subs, err, _ = parse_structured_plan_ex(raw, ["compliance"], Q)
    assert err is None
    assert subs[0]["needs_context"] == "no" and subs[0]["context_evidence"] == "none"
    assert all("needs_context" not in s for s in subs[1:])


# --- routing in the compliance agent ---------------------------------------------
def test_without_the_field_the_regex_fallback_is_unchanged():
    assert route_after_classify({"query": Q}) == "clarify"
    assert route_after_classify({"query": FU}) == "clarify"
    assert is_context_free_followup(Q) is True


def test_validated_no_skips_clarify():
    assert route_after_classify({"query": Q, "needs_context": "no"}) == "plan"


@pytest.mark.parametrize("val", ["yes", "maybe", "", None, 5])
def test_anything_but_no_never_changes_the_route(val):
    assert route_after_classify({"query": FU, "needs_context": val}) == "clarify"
    assert route_after_classify({"query": "what is a CTR", "needs_context": val}) == "plan"


def test_handle_only_accepts_the_safe_direction():
    class _Boom:
        def search(self, *a, **k):
            raise AssertionError("retrieval must not run")

    class _Llm:
        model_id = "fake"

        def summarize(self, *a, **k):
            raise AssertionError("not reached")

    g = ComplianceAgentGraph(llm=_Llm(), retriever=_Boom())
    out = g.handle(FU, needs_context="yes")  # "yes" is ignored: still the clarification, no retrieval
    assert "not sure what" in out.answer


# --- orchestrator dispatch --------------------------------------------------------
class _Chat:
    model_id = "fake"

    def __init__(self, plan):
        self.plan, self.n = plan, 0

    def chat(self, system_prompt, user_message):
        self.n += 1
        return self.plan if self.n == 1 else "VALID"


class _Rec:
    def __init__(self):
        self.seen = []

    def handle(self, query, needs_context=None):
        self.seen.append(needs_context)
        return SimpleNamespace(answer="ok", trace=[])


def _dispatch(plan, user):
    rec = _Rec()
    OrchestratorGraph(llm=_Chat(plan), agents={"compliance": rec}).handle(user)
    return rec.seen


def test_only_a_consistent_no_reaches_the_agent(monkeypatch):
    monkeypatch.delenv("USE_STRUCTURED_PLAN", raising=False)
    assert _dispatch("compliance: risk analysis for health IT | context_quote | none | needs_context | no", Q) == ["no"]
    assert _dispatch("compliance: what does it require | context_quote | what does it require | needs_context | yes", FU) == [None]
    assert _dispatch("compliance: what does it require | context_quote | it require | needs_context | no", FU) == [None]
    assert _dispatch("compliance: risk analysis for health IT", Q) == [None]


def test_agents_that_do_not_take_the_kwarg_are_not_passed_it(monkeypatch):
    monkeypatch.delenv("USE_STRUCTURED_PLAN", raising=False)

    class _Plain:
        def handle(self, query):
            return SimpleNamespace(answer="ok", trace=[])

    out = OrchestratorGraph(llm=_Chat("compliance: x | context_quote | none | needs_context | no"), agents={"compliance": _Plain()}).handle(Q)
    assert out.answer


# --- prompts ------------------------------------------------------------------
def test_both_prompts_carry_the_same_description_of_the_field():
    assert "needs_context" in PLANNER_SYSTEM_PROMPT and NEEDS_CONTEXT_DESC in PLANNER_SYSTEM_PROMPT
    assert "needs_context" in STRUCTURED_PLANNER_SYSTEM_PROMPT and NEEDS_CONTEXT_DESC in STRUCTURED_PLANNER_SYSTEM_PROMPT
    assert "health IT systems" in NEEDS_CONTEXT_DESC and "NOT a pronoun" in NEEDS_CONTEXT_DESC
