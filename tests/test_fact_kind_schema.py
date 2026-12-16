"""GitHub #61/#64, schema version: the structured Planner states what KIND of fact a compliance question wants
(`fact_kind`: retention / deadline / threshold) after quoting the user's own words as `fact_evidence`; code trusts it
only when the quote really is in the user's message, and it then replaces the retention-vs-deadline regexes.
Missing, malformed or unsupported fields fall back to the regex behaviour. Free: fake LLMs, no AWS, no network."""
import json
from types import SimpleNamespace

import pytest

from agents import ComplianceAgentGraph
from orchestrator_agent import OrchestratorGraph
from structured_planner_prompts import STRUCTURED_PLANNER_SYSTEM_PROMPT, build_structured_planner_message
from subtask_schema import parse_structured_plan, validated_fact_kind
from test_retention_multiturn import HIST, RESOLVED, _LLM, _Retriever, IDS
from threshold_facts import (CTR_DEADLINE_QUERY, bsa_extra_query, deadline_facts, hipaa_retention_query,
                             missing_deadline_notes, retention_question)

# Wording the regexes cannot recognise as retention ("hang on to" has no keep/retain/store verb).
ASKED = "how long do we hang on to them for"
AGENTS = ["compliance", "research"]


def _item(**kw):
    return {"agent": "compliance", "task": "t", **kw}


def _parse(*items):
    subtasks, err = parse_structured_plan(json.dumps(list(items)), AGENTS)
    assert err is None
    return subtasks


# ---- parsing ---------------------------------------------------------------------------------------------------

def test_wellformed_fact_fields_are_kept():
    s = _parse(_item(fact_evidence="how long do we keep", fact_kind="Retention"))[0]
    assert (s["fact_kind"], s["fact_evidence"]) == ("retention", "how long do we keep")


@pytest.mark.parametrize("bad", [
    {"fact_kind": "retention"},                                   # evidence missing
    {"fact_kind": "retention", "fact_evidence": "   "},           # blank evidence
    {"fact_kind": "retention", "fact_evidence": 7},               # wrong type
    {"fact_kind": "retention", "fact_evidence": ["a", "b"]},
    {"fact_kind": "forever", "fact_evidence": "how long do we keep"},  # unknown kind
    {"fact_kind": "none", "fact_evidence": "how long do we keep"},     # "none" = no opinion
    {"fact_kind": None, "fact_evidence": "how long do we keep"},
    {"fact_kind": ["retention"], "fact_evidence": "how long do we keep"},
    {"fact_evidence": "how long do we keep"},
    {},
])
def test_missing_or_malformed_fact_fields_are_dropped_not_raised(bad):
    s = _parse(_item(**bad))[0]
    assert "fact_kind" not in s and "fact_evidence" not in s
    assert s["agent"] == "compliance"  # the subtask itself still dispatches


def test_fact_fields_only_kept_for_compliance_subtasks():
    s = _parse({"agent": "research", "task": "t", "fact_kind": "retention", "fact_evidence": "how long do we keep"})[0]
    assert "fact_kind" not in s


# ---- validation against the user's own words -------------------------------------------------------------------

def test_evidence_must_be_in_the_users_words_case_and_whitespace_insensitive():
    sub = {"fact_kind": "retention", "fact_evidence": "How long do  we KEEP"}
    assert validated_fact_kind(sub, "ok, so how long do we keep them?") == "retention"


@pytest.mark.parametrize("sub", [
    {"fact_kind": "retention", "fact_evidence": "how long to keep CTRs after filing"},  # the planner's rewrite, not the user's words
    {"fact_kind": "retention", "fact_evidence": "keep"},                                # too short to mean anything
    {"fact_kind": "retention", "fact_evidence": ""},
    {"fact_kind": "retention"},
    {"fact_kind": "bogus", "fact_evidence": "how long do we hang on"},
    {"fact_kind": "retention", "fact_evidence": None},
    {"fact_evidence": "how long do we hang on"},
    {},
])
def test_untrusted_evidence_gives_no_fact_kind(sub):
    assert validated_fact_kind(sub, ASKED) is None


@pytest.mark.parametrize("sub,user", [(None, ASKED), ("x", ASKED), ({"fact_kind": "retention", "fact_evidence": "abcdefg"}, None)])
def test_validation_never_raises(sub, user):
    assert validated_fact_kind(sub, user) is None


# ---- the decision itself ---------------------------------------------------------------------------------------

def test_fact_kind_replaces_the_regex_in_both_directions():
    assert retention_question("how long do we keep the SAR records")  # regex alone says retention...
    assert retention_question("how long do we keep the SAR records", fact_kind="deadline") is False  # ...schema wins
    assert retention_question("how long do we have to file a SAR", fact_kind="retention") is True
    assert retention_question(RESOLVED[0], fact_kind="retention") is True  # the rewrite regex gets wrong


def test_unknown_or_absent_fact_kind_falls_back_to_the_regex():
    for fk in (None, "", "none", "bogus", 3):
        assert retention_question("how long do we keep the SAR records", fact_kind=fk)
        assert not retention_question("how long do we have to file a SAR", fact_kind=fk)


def test_downstream_helpers_follow_fact_kind():
    task = RESOLVED[0]
    assert bsa_extra_query(task, ASKED) == CTR_DEADLINE_QUERY  # regex alone: ASKED is not recognised, deadline search
    assert bsa_extra_query(task, ASKED, "retention") != CTR_DEADLINE_QUERY
    assert not any("must be filed" in f for f in deadline_facts(task, IDS, ASKED, "retention"))
    assert any("must be filed" in f for f in deadline_facts(task, IDS, ASKED, "deadline"))
    assert not any("15 days" in n for n in missing_deadline_notes("Soon.", task, IDS, ASKED, "retention"))
    assert hipaa_retention_query("how long do we hang on to the HIPAA breach records for 300 patients' PHI", None, "retention")


# ---- prompt contract -------------------------------------------------------------------------------------------

def test_prompt_puts_evidence_before_kind_before_references_and_delimits_the_user_request():
    p = STRUCTURED_PLANNER_SYSTEM_PROMPT
    assert p.index('"fact_evidence"') < p.index('"fact_kind"') < p.index('"entity_ref"')
    msg = build_structured_planner_message("hello <there>", "", None)
    assert "<user_request>\nhello <there>\n</user_request>" in msg


# ---- end to end through the Orchestrator -----------------------------------------------------------------------

class _Planner:
    """First chat call = structured Planner (one compliance subtask), second = Verifier (VALID)."""

    model_id = "fake-planner"

    def __init__(self, **fact):
        self.fact, self.n = fact, 0

    def chat(self, system_prompt, user_message):
        self.n += 1
        if self.n > 1:
            return "VALID"
        return json.dumps([{"agent": "compliance", "task": RESOLVED[0], "content_source": {"kind": "self"}, **self.fact}])


@pytest.fixture(autouse=True)
def _structured_on(monkeypatch):
    monkeypatch.setenv("USE_STRUCTURED_PLAN", "1")


def _run(asked, **fact):
    comp = ComplianceAgentGraph(llm=_LLM(), retriever=_Retriever())
    return OrchestratorGraph(llm=_Planner(**fact), agents={"compliance": comp}).handle(asked, history=HIST)


def test_control_regex_alone_misses_this_wording_and_the_deadline_paragraph_appears():
    assert "Deadline (checked against" in _run(ASKED).answer


def test_schema_retention_with_valid_evidence_removes_the_deadline_paragraph():
    r = _run(ASKED, fact_evidence="how long do we hang on to them", fact_kind="retention")
    assert "Deadline (checked against" not in r.answer
    assert any("fact_kind=retention" in line for line in r.trace)


def test_evidence_not_in_the_users_words_is_ignored_and_behaviour_is_unchanged():
    r = _run(ASKED, fact_evidence="how long must a bank retain records", fact_kind="retention")
    assert "Deadline (checked against" in r.answer
    assert any("ignored planner fact_kind" in line for line in r.trace)


def test_malformed_fact_fields_never_raise_and_keep_todays_behaviour():
    r = _run(ASKED, fact_evidence={"x": 1}, fact_kind=["retention"])
    assert "Deadline (checked against" in r.answer


def test_a_true_deadline_question_still_gets_its_deadline_note():
    r = _run("how long do we have to file one", fact_evidence="how long do we have to file", fact_kind="deadline")
    assert "Deadline (checked against" in r.answer


def test_deadline_kind_overrides_a_regex_retention_false_positive():
    asked = "how long do we keep the clock running before we have to file one"
    r = _run(asked, fact_evidence="how long do we keep the clock running", fact_kind="deadline")
    assert "Deadline (checked against" in r.answer


class _Recorder:
    def __init__(self):
        self.kwargs = []

    def handle(self, query, fact_kind=None):
        self.kwargs.append(fact_kind)
        return SimpleNamespace(answer="ok", trace=[])


class _NoKwarg:
    def handle(self, query):
        return SimpleNamespace(answer="ok", trace=[])


def test_fact_kind_is_passed_only_when_validated_and_only_to_agents_that_accept_it():
    rec = _Recorder()
    OrchestratorGraph(llm=_Planner(fact_evidence="how long do we hang on", fact_kind="retention"), agents={"compliance": rec}).handle(ASKED, history=HIST)
    OrchestratorGraph(llm=_Planner(fact_evidence="never said this", fact_kind="retention"), agents={"compliance": rec}).handle(ASKED, history=HIST)
    assert rec.kwargs == ["retention", None]
    plain = _NoKwarg()
    OrchestratorGraph(llm=_Planner(fact_evidence="how long do we hang on", fact_kind="retention"), agents={"compliance": plain}).handle(ASKED, history=HIST)


def test_compliance_handle_ignores_a_bogus_fact_kind():
    comp = ComplianceAgentGraph(llm=_LLM(), retriever=_Retriever())
    assert "Deadline (checked against" in comp.handle(RESOLVED[0], fact_kind="bogus").answer
    assert "Deadline (checked against" not in comp.handle(RESOLVED[0], fact_kind="retention").answer


# GitHub #128: "look up the CTR threshold and email Sam the summary" reached compliance as a reworded task whose
# retrieval query missed 31 CFR 1010.311. A validated "threshold" kind on a CTR question adds a standalone search.
def test_threshold_kind_on_a_ctr_question_adds_the_threshold_search():
    from threshold_facts import CTR_THRESHOLD_QUERY
    task = "look up the Currency Transaction Report (CTR) filing threshold under the BSA and summarize it"
    assert bsa_extra_query(task, None, "threshold") == CTR_THRESHOLD_QUERY
    assert "10,000" in CTR_THRESHOLD_QUERY


@pytest.mark.parametrize("q,kind", [
    ("what is the CTR threshold", None),                  # no validated kind: unchanged
    ("what is the SAR threshold", "threshold"),            # not a CTR question
    ("how long do we keep CTRs", "retention"),
])
def test_threshold_search_is_not_added_elsewhere(q, kind):
    from threshold_facts import CTR_THRESHOLD_QUERY
    assert bsa_extra_query(q, None, kind) != CTR_THRESHOLD_QUERY


@pytest.mark.parametrize("answer", [
    "I wasn't able to confirm the CTR threshold. The excerpts do not state the dollar figure.",
    "I was not able to determine the threshold from the retrieved text.",
])
def test_failed_compliance_answer_counts_as_nothing_to_send(answer):
    from orchestrator_agent import _is_empty_answer
    assert _is_empty_answer(answer)
