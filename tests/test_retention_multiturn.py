"""GitHub #64 leftover: a retention-only follow-up inside a conversation must not get a "Deadline (checked against ...)"
paragraph. Free: fake LLMs and a fake retriever, no AWS, no network.

Cause: in a conversation the Orchestrator hands the compliance agent the Planner's resolved rewrite of the follow-up,
not the user's words. The rewrite can use "file"/"filing" as a time anchor ("how long to keep CTRs and SARs after
filing them"), which switches retention_question() off, so the deadline facts came back and (with 31 CFR 1010.306
retrieved by the CTR deadline search that "how long" + CTR also triggers) were appended. The fix decides
retention-vs-deadline from the user's own question as well, passed down for one-subtask plans only.
"""
import json
import re
from pathlib import Path
from types import SimpleNamespace

import pytest

from agents import ComplianceAgentGraph, planner_node
from orchestrator_agent import OrchestratorGraph, history_entry
from threshold_facts import (CTR_DEADLINE_QUERY, RETENTION_QUERY, bsa_extra_query, deadline_facts, hipaa_retention_query,
                             missing_deadline_notes, retention_question)

KB = {e["id"]: re.sub(r"\s+", " ", e["text"]) for e in json.loads((Path(__file__).resolve().parent.parent / "data" / "kb.json").read_text())}
IDS = ["31 CFR 1010.306", "31 CFR 1020.320", "31 CFR 1010.430"]
ASKED = "how long do we keep them for"
# What the Planner can resolve that follow-up into after CTR/SAR deadline turns (rewording varies run to run).
RESOLVED = [
    "How long must a bank retain records of CTRs and SARs after filing them?",
    "how long must a bank keep copies of the reports it has to file (CTR and SAR), and under which regulation",
    "how long do banks keep CTR and SAR records once we file them?",
]
ANSWER = "Keep the records for the required period."


@pytest.mark.parametrize("task", RESOLVED)
def test_rewrite_with_filing_words_alone_is_not_recognised_as_retention(task):
    """The failing case, offline: with only the rewrite, deadline facts come back and are appended."""
    assert not retention_question(task)
    assert any("must be filed within 15 days" in f for f in deadline_facts(task, IDS))
    assert any("Deadline (checked against" in n for n in missing_deadline_notes(ANSWER, task, IDS))


@pytest.mark.parametrize("task", RESOLVED)
def test_users_own_retention_question_settles_it_no_deadline_facts_or_notes(task):
    assert retention_question(task, ASKED)
    assert not any("must be filed" in f or "must file" in f for f in deadline_facts(task, IDS, ASKED))
    assert not any("30 calendar days" in n or "15 days" in n for n in missing_deadline_notes(ANSWER, task, IDS, ASKED))


@pytest.mark.parametrize("task", RESOLVED)
def test_ctr_deadline_search_is_skipped_for_a_retention_question(task):
    assert bsa_extra_query(task) == CTR_DEADLINE_QUERY  # the rewrite alone searches the CTR deadline text
    assert bsa_extra_query(task, ASKED) != CTR_DEADLINE_QUERY


def test_genuine_deadline_follow_up_in_the_same_conversation_keeps_its_deadline_facts():
    asked = "how long do we have to file them"
    task = "How long does a bank have to file a Suspicious Activity Report after detecting the facts?"
    assert not retention_question(task, asked)
    assert any("30 calendar days" in f for f in deadline_facts(task, IDS, asked))
    assert any("30 calendar days" in n for n in missing_deadline_notes("Soon.", task, IDS, asked))


def test_a_deadline_rewrite_is_never_turned_into_retention_by_asked_none_or_empty():
    task = "how long do we have to file a SAR"
    for asked in (None, "", "thanks"):
        assert not retention_question(task, asked)


def test_bare_cases_from_pr_83_are_unchanged():
    assert retention_question("how long do we keep the SAR records")
    assert not retention_question("how long do we have to file a SAR")
    assert hipaa_retention_query("how long do we keep the HIPAA breach records for 300 patients' PHI")
    assert hipaa_retention_query("how long do we keep the HIPAA breach records for 300 patients' PHI", "who do we notify") != ""


def _state(query, asked=None):
    s = {"query": query, "intent": {"intent": "ctr_filing", "has_signal": True, "description": "d", "confidence": 0.5}, "trace": []}
    if asked:
        s["asked"] = asked
    return s


def test_planner_node_skips_the_ctr_deadline_search_when_the_user_asked_retention():
    task = RESOLVED[0]
    assert planner_node(_state(task))["plan"]["extra_query"] == CTR_DEADLINE_QUERY
    assert planner_node(_state(task, ASKED))["plan"]["extra_query"] != CTR_DEADLINE_QUERY


class _Retriever:
    """Always returns the CTR deadline, SAR retention and general retention sections, as the failing run had."""

    def search(self, query, top_k=3, **_bias):
        return [{"source_id": sid, "title": sid, "text": KB[sid], "score": 0.6, "chunk": 0} for sid in IDS]


class _LLM:
    model_id = "fake"

    def __init__(self):
        self.calls = []

    def summarize(self, query, intent_description, evidence):
        self.calls.append(query)
        return "A bank keeps a copy of each SAR and CTR record for five years (31 CFR 1010.430(d))."

    def respond_ungrounded(self, query):
        return "n/a"


class _Planner:
    """Chat fake: the first call is the Planner (one compliance subtask with the given resolved task), the second the
    Verifier (VALID)."""

    model_id = "fake-planner"

    def __init__(self, task):
        self.task, self.n = task, 0

    def chat(self, system_prompt, user_message):
        self.n += 1
        return f"compliance: {self.task}" if self.n == 1 else "VALID"


HIST = [
    {"query": "what is the SAR filing deadline", "answer": "A bank must file a SAR within 30 calendar days (31 CFR 1020.320(b)(3)).", "subtasks": []},
    {"query": "and the CTR deadline", "answer": "A CTR must be filed within 15 days (31 CFR 1010.306).", "subtasks": []},
]


@pytest.mark.parametrize("task", RESOLVED)
def test_end_to_end_retention_follow_up_after_deadline_turns_gets_no_deadline_paragraph(task):
    comp = ComplianceAgentGraph(llm=_LLM(), retriever=_Retriever())
    orch = OrchestratorGraph(llm=_Planner(task), agents={"compliance": comp})
    result = orch.handle(ASKED, history=HIST)
    assert "Deadline (checked against" not in result.answer


@pytest.mark.parametrize("task", RESOLVED)
def test_end_to_end_without_the_user_question_the_bug_shows(task):
    """Control: calling the compliance agent with only the rewrite reproduces the appended paragraph."""
    comp = ComplianceAgentGraph(llm=_LLM(), retriever=_Retriever())
    assert "Deadline (checked against" in comp.handle(task).answer


def test_end_to_end_genuine_deadline_follow_up_still_gets_its_deadline_note():
    task = "How long does a bank have to file a Suspicious Activity Report?"
    comp = ComplianceAgentGraph(llm=_LLM(), retriever=_Retriever())
    orch = OrchestratorGraph(llm=_Planner(task), agents={"compliance": comp})
    result = orch.handle("how long do we have to file one", history=HIST)
    assert "Deadline (checked against 31 CFR 1020.320" in result.answer


class _Recorder:
    def __init__(self):
        self.kwargs = []

    def handle(self, query, user_question=None):
        self.kwargs.append(user_question)
        return SimpleNamespace(answer="ok", trace=[])


class _NoKwarg:
    def __init__(self):
        self.calls = []

    def handle(self, query):
        self.calls.append(query)
        return SimpleNamespace(answer="ok", trace=[])


def test_user_question_is_passed_for_a_single_subtask_plan_only():
    rec = _Recorder()
    OrchestratorGraph(llm=_Planner("how long to keep SARs"), agents={"compliance": rec}).handle(ASKED, history=HIST)
    assert rec.kwargs == [ASKED]


def test_agents_without_the_kwarg_are_not_passed_it():
    plain = _NoKwarg()
    OrchestratorGraph(llm=_Planner("how long to keep SARs"), agents={"compliance": plain}).handle(ASKED, history=HIST)
    assert len(plain.calls) == 1


def test_history_entry_round_trip_is_unaffected():
    assert history_entry("q", SimpleNamespace(answer="a", trace=[]))["query"] == "q"


# --- the hint block (answer_hints -> threshold_block -> deadline_facts) must also see the user's own question -------

@pytest.mark.parametrize("task", RESOLVED)
def test_hint_block_uses_retention_facts_only_when_the_user_asked_retention(task):
    from answer_hints import answer_hints
    from threshold_facts import threshold_block
    for block in (answer_hints(task, "ctr_filing", IDS, ASKED), threshold_block(task, IDS, ASKED)):
        assert "30 calendar days" not in block and "15 days" not in block
        assert "five years" in block or "5 years" in block


@pytest.mark.parametrize("task", RESOLVED)
def test_hint_block_without_asked_is_unchanged_and_shows_the_gap(task):
    from answer_hints import answer_hints
    for asked in (None, ""):
        assert "15 days" in answer_hints(task, "ctr_filing", IDS, asked)


def test_hint_block_genuine_deadline_question_keeps_its_deadline_facts():
    from answer_hints import answer_hints
    asked = "how long do we have to file them"
    task = "How long does a bank have to file a Suspicious Activity Report after detecting the facts?"
    assert "30 calendar days" in answer_hints(task, "sar_filing", IDS, asked)


def test_hint_block_bare_cases_unchanged():
    from answer_hints import answer_hints
    assert "30 calendar days" not in answer_hints("how long do we keep the SAR records", "sar_filing", IDS)
    assert "30 calendar days" in answer_hints("how long do we have to file a SAR", "sar_filing", IDS)


@pytest.mark.parametrize("task", RESOLVED)
def test_summarizer_node_passes_the_users_question_to_the_hint_block(task):
    from agents import summarizer_node
    seen = []

    class _Capture(_LLM):
        def summarize(self, query, intent_description, evidence):
            seen.append(intent_description)
            return "Keep them five years."

    state = _state(task, ASKED)
    state.update({"evidence": [{"source_id": s, "title": s, "text": KB[s], "score": 0.6, "chunk": 0} for s in IDS],
                  "verification": {"grounded": True, "citations": IDS}})
    summarizer_node(state, llm=_Capture())
    assert "15 days" not in seen[0] and "30 calendar days" not in seen[0]
