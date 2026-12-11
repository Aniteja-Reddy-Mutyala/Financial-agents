"""GitHub #14/#15: ONE shared parser for the typed suffix of a free-text compliance planner line
(planner_agent.split_planner_suffix). It reads the labels security_rule / legal_process / context_quote /
needs_context in any order, tolerates a dropped context_quote label, case/space noise and a stray period, and refuses
ambiguous input. Quotes are still validated against the user's own words downstream. Free: no LLM, no network."""
import random
from types import SimpleNamespace

import pytest

from orchestrator_agent import OrchestratorGraph
from planner_agent import _parse_plan_ex, split_planner_suffix
from subtask_schema import validated_fact_kind, validated_needs_context

Q = "Do we need a risk analysis for our health IT systems?"
SUB = "compliance: risk analysis for health IT systems"


def split(suffix, user=Q, base="risk analysis for health IT systems"):
    return split_planner_suffix(f"{base} | {suffix}")


# --- the shape seen in the real browser run ----------------------------------------------------------------
def test_merged_suffix_with_dropped_context_quote_label():
    task, f = split("security_rule | none | needs_context | no")
    assert task == "risk analysis for health IT systems"
    assert f == {"needs_context": "no", "context_evidence": "none"}
    assert validated_needs_context(f, Q) == "no" and validated_fact_kind(f, Q) is None


def test_merged_shape_through_the_plan_parser():
    subs, _ = _parse_plan_ex(SUB + " | security_rule | none | needs_context | no", ["compliance"], Q)
    assert subs == [{"agent": "compliance", "task": "risk analysis for health IT systems",
                     "needs_context": "no", "context_evidence": "none"}]


def test_legal_process_merged_with_needs_context():
    _, f = split("legal_process | none | needs_context | no")
    assert f == {"needs_context": "no", "context_evidence": "none"}


# --- normal shapes, any order --------------------------------------------------------------------------------
def test_standard_shapes():
    assert split("context_quote | none | needs_context | no")[1] == {"needs_context": "no", "context_evidence": "none"}
    assert split("security_rule | risk analysis")[1] == {"fact_kind": "security_rule", "fact_evidence": "risk analysis"}
    assert split("legal_process | a subpoena")[1] == {"fact_kind": "legal_process", "fact_evidence": "a subpoena"}


@pytest.mark.parametrize("suffix", [
    "security_rule | risk analysis | context_quote | none | needs_context | no",
    "context_quote | none | needs_context | no | security_rule | risk analysis",
    "needs_context | no | context_quote | none | security_rule | risk analysis",
    "needs_context | no | security_rule | risk analysis | context_quote | none",
])
def test_any_order(suffix):
    task, f = split(suffix)
    assert task == "risk analysis for health IT systems"
    assert f == {"fact_kind": "security_rule", "fact_evidence": "risk analysis", "needs_context": "no", "context_evidence": "none"}


def test_legal_process_with_context():
    _, f = split("legal_process | a subpoena | context_quote | that | needs_context | yes")
    assert f == {"fact_kind": "legal_process", "fact_evidence": "a subpoena", "needs_context": "yes", "context_evidence": "that"}


def test_security_rule_quote_then_needs_context_without_context_label():
    # the quote is real, so the unlabeled piece is ambiguous: keep the tag, ignore the decision (regex check runs)
    _, f = split("security_rule | risk analysis | needs_context | no")
    assert f == {"fact_kind": "security_rule", "fact_evidence": "risk analysis"}


@pytest.mark.parametrize("suffix", [
    "SECURITY_RULE | risk analysis", "  Security_Rule  |  risk analysis  ", "security_rule. | risk analysis",
    "security_rule | risk analysis.", "security_rule | risk analysis .", "security_rule | risk analysis |",
])
def test_case_whitespace_and_stray_period(suffix):
    task, f = split(suffix)
    assert task == "risk analysis for health IT systems" and f == {"fact_kind": "security_rule", "fact_evidence": "risk analysis"}


def test_decision_with_period_and_case():
    assert split("context_quote | none | needs_context | No.")[1]["needs_context"] == "no"


# --- two kinds at once keep the old behaviour: the later real quote wins ---------------------------------------
def test_two_kinds_later_wins_and_task_is_clean():
    task, f = split("security_rule | risk analysis | legal_process | a subpoena")
    assert task == "risk analysis for health IT systems" and f == {"fact_kind": "legal_process", "fact_evidence": "a subpoena"}
    assert split("security_rule | risk analysis | legal_process | none")[1] == {"fact_kind": "security_rule", "fact_evidence": "risk analysis"}


# --- refusals: nothing parsed, task untouched ------------------------------------------------------------------
@pytest.mark.parametrize("suffix", [
    "security_rule", "security_rule |", "security_rule | ", "legal_process |   ", "a | b",
    "context_quote | none", "context_quote | none | needs_context", "context_quote | none | needs_context | maybe",
    "context_quote | none | needs_context | yes | no", "needs_context | no",
    "other | none | needs_context | no",
    "security_rule | a | security_rule | b", "needs_context | no | needs_context | yes",
    "context_quote | none | no",  # needs_context label dropped: not guessed
])
def test_malformed_or_ambiguous_is_left_alone(suffix):
    task = f"risk analysis | {suffix}"
    assert split_planner_suffix(task) == (task, {})


@pytest.mark.parametrize("task", ["", "plain", "|", "||||", " | ", None, 5, "x" * 5000])
def test_degenerate_inputs(task):
    out = split_planner_suffix(task)
    assert out == (task, {})


def test_only_compliance_lines_are_parsed():
    subs, _ = _parse_plan_ex("research: x | security_rule | none | needs_context | no", ["compliance", "research"], "x")
    assert subs == [{"agent": "research", "task": "x | security_rule | none | needs_context | no"}]


# --- quotes are still validated downstream -----------------------------------------------------------------------
def test_quote_not_in_the_users_words_is_ignored_downstream():
    _, f = split("security_rule | ransomware attack | context_quote | that one | needs_context | yes")
    assert f["fact_kind"] == "security_rule"
    assert validated_fact_kind(f, Q) is None
    assert validated_needs_context(f, Q) is None


def test_no_with_a_quoted_pronoun_is_rejected_downstream():
    _, f = split("context_quote | it | needs_context | no")
    assert validated_needs_context(f, "what does it require?") is None


# --- robustness ----------------------------------------------------------------------------------------------------
def test_very_long_lines_do_not_raise_or_hang():
    base = "x " * 20000
    assert split_planner_suffix(base + "| security_rule | none | needs_context | no")[1] == {"needs_context": "no", "context_evidence": "none"}
    junk = " | ".join(["security_rule", "none"] * 20000)
    assert split_planner_suffix("a | " + junk) == ("a | " + junk, {})  # duplicate labels
    assert split_planner_suffix("|" * 100000) == ("|" * 100000, {})


_TOKENS = ["security_rule", "legal_process", "context_quote", "needs_context", "Needs_Context.", "none", "yes", "no", "No.",
           "", " ", "risk analysis", "health IT", "a subpoena", "that one", "it", "x|y", "é中", "NONE", "|", "."]


def test_fuzz_never_raises_and_accepted_quotes_are_in_the_users_words():
    rng = random.Random(14)
    user = "Do we need a risk analysis for our health IT systems? We got a subpoena."
    for _ in range(4000):
        line = " | ".join(rng.choice(_TOKENS) for _ in range(rng.randint(1, 9)))
        task, f = split_planner_suffix(line)
        assert isinstance(task, str) and set(f) <= {"fact_kind", "fact_evidence", "needs_context", "context_evidence"}
        subs, _ = _parse_plan_ex("compliance: " + line, ["compliance"], user)
        for s in subs:
            kind = validated_fact_kind(s, user)
            if kind is not None:
                assert " ".join(s["fact_evidence"].casefold().split()) in " ".join(user.casefold().split())
            if validated_needs_context(s, user) == "yes":
                assert " ".join(s["context_evidence"].casefold().split()) in " ".join(user.casefold().split())
            assert set(s) <= {"agent", "task", "fact_kind", "fact_evidence", "needs_context", "context_evidence"}


# --- end to end: the shape from the real browser run reaches the compliance agent as a validated "no" ---------------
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

    def handle(self, query, fact_kind=None, needs_context=None):
        self.seen.append((fact_kind, needs_context))
        return SimpleNamespace(answer="ok", trace=[])


@pytest.mark.parametrize("suffix,expected", [
    ("security_rule | none | needs_context | no", (None, "no")),  # the observed merge
    ("needs_context | no | context_quote | none | security_rule | a risk analysis for our health IT systems", ("security_rule", "no")),
    ("security_rule | a risk analysis for our health IT systems", ("security_rule", None)),
    ("security_rule | a quote the user never wrote | needs_context | no", (None, None)),
    ("context_quote | none | no", (None, None)),
])
def test_dispatch_of_garbled_suffixes(monkeypatch, suffix, expected):
    monkeypatch.delenv("USE_STRUCTURED_PLAN", raising=False)
    rec = _Rec()
    OrchestratorGraph(llm=_Chat(f"compliance: risk analysis for health IT systems | {suffix}"), agents={"compliance": rec}).handle(Q)
    assert rec.seen == [expected]
