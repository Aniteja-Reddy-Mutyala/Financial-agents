"""GitHub #14, default (free-text) planner path: a compliance line may end with ' | security_rule | <quote>'. The quote is
checked against the user's own words before the compliance agent sees the tag (same rule as the structured path).
Free: fake LLMs, no AWS, no network."""
from types import SimpleNamespace

import pytest

from orchestrator_agent import OrchestratorGraph
from orchestrator_prompts import PLANNER_SYSTEM_PROMPT, SECURITY_RULE_DESC
from planner_agent import _parse_plan_ex, _split_security_rule_tag
from structured_planner_prompts import STRUCTURED_PLANNER_SYSTEM_PROMPT


def test_free_text_tag_is_split_off_the_task_and_kept_as_typed_fields():
    subs, _ = _parse_plan_ex("compliance: protect ePHI from malware | security_rule | ePHI from malware", ["compliance"], "x")
    assert subs == [{"agent": "compliance", "task": "protect ePHI from malware",
                     "fact_kind": "security_rule", "fact_evidence": "ePHI from malware"}]


@pytest.mark.parametrize("task", [
    "plain task", "a | b", "task | security_rule", "task | security_rule |", "task | Other | quote", "", "x | security_rule |   ",
])
def test_free_text_without_a_complete_tag_is_left_alone(task):
    assert _split_security_rule_tag(task) == (task, {})


def test_free_text_tag_is_only_read_on_compliance_lines():
    subs, _ = _parse_plan_ex("research: look up ransomware | security_rule | ransomware", ["compliance", "research"], "x")
    assert subs == [{"agent": "research", "task": "look up ransomware | security_rule | ransomware"}]


def test_split_never_raises_on_non_strings():
    assert _split_security_rule_tag(None) == (None, {})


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


def test_default_planner_tag_reaches_the_compliance_agent_only_when_the_quote_is_in_the_users_words(monkeypatch):
    monkeypatch.delenv("USE_STRUCTURED_PLAN", raising=False)
    user = "keeping electronic PHI safe from hackers"
    assert _dispatch("compliance: keep ePHI safe from hackers | security_rule | PHI safe from hackers", user) == ["security_rule"]
    assert _dispatch("compliance: keep ePHI safe from hackers | security_rule | invented words here", user) == [None]
    assert _dispatch("compliance: keep ePHI safe from hackers", user) == [None]


def test_both_prompts_carry_the_same_description_of_the_tag():
    assert "| security_rule |" in PLANNER_SYSTEM_PROMPT and SECURITY_RULE_DESC in PLANNER_SYSTEM_PROMPT
    assert SECURITY_RULE_DESC in STRUCTURED_PLANNER_SYSTEM_PROMPT
    assert "NOT bank" in SECURITY_RULE_DESC and "NOT breach reporting" in SECURITY_RULE_DESC
