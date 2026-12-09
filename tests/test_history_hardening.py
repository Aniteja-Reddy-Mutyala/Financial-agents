"""Malformed chat history must never make an entry point raise. A UI (or any
caller) may pass non-dict entries or dicts with None/non-string values; the
bad entries are skipped or repaired once, by orchestrator_prompts.clean_history,
and valid entries behave exactly as before. Offline: fake LLM, stub agents."""
import json
from types import SimpleNamespace

import pytest

from orchestrator_agent import OrchestratorGraph
from orchestrator_prompts import build_planner_message, clean_history, format_history
from planner_agent import PlannerGraph, case_ids_in_history
from verifier_agent import VerifierGraph
from verifier_prompts import build_verifier_message

GOOD = {"query": "q", "answer": "a"}
BAD_HISTORIES = [
    ["x", None, 3, GOOD],
    [["a", "b"], 1.5, True, GOOD],
    [{"query": None, "answer": None}, GOOD],
    [{"answer": "only answer"}, {"query": "only query"}, GOOD],
    [{"query": 5, "answer": ["x"], "subtasks": "nope", "case_id": "7"}, GOOD],
    [{"query": "q", "answer": "a", "subtasks": [None, "x", {"agent": None}]}],
    "a string", 42, {"query": "q"}, None, [], (),
]


class _Llm:
    model_id = "fake"

    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []

    def chat(self, system_prompt, user_message):
        self.calls.append(user_message)
        return self.replies.pop(0) if self.replies else "VALID"


class _Agent:
    def __init__(self):
        self.calls = []

    def handle(self, query):
        self.calls.append(query)
        return SimpleNamespace(answer="done", trace=[])


def test_clean_history_skips_non_dicts_and_keeps_valid_entries_unchanged():
    out = clean_history(["x", None, 3, GOOD])
    assert out == [GOOD]
    assert out[0] is GOOD  # valid entries pass through untouched


@pytest.mark.parametrize("bad", [None, "str", 5, {"query": "q"}, []])
def test_clean_history_non_list_gives_empty(bad):
    assert clean_history(bad) == []


def test_clean_history_repairs_malformed_dicts():
    (e,) = clean_history([{"query": None, "answer": 7, "subtasks": "x"}])
    assert e["query"] == "" and e["answer"] == "7" and e["subtasks"] == []
    (e,) = clean_history([{"subtasks": [None, "x", {"agent": "case"}]}])
    assert e["subtasks"] == [{"agent": "case"}]


@pytest.mark.parametrize("hist", BAD_HISTORIES)
def test_prompt_builders_and_case_ids_never_raise(hist):
    format_history(hist)
    build_planner_message("hello", history=hist)
    build_verifier_message("hello", [{"agent": "case", "task": "t"}], ["case"], hist)
    assert isinstance(case_ids_in_history(hist), list)


def test_valid_entry_still_reaches_the_prompt():
    msg = build_planner_message("hello", history=["x", None, GOOD])
    assert "User: q" in msg and "Assistant: a" in msg


def test_case_id_from_valid_entry_survives_bad_neighbours():
    hist = ["x", None, {"query": "q", "answer": "opened", "case_id": 9}]
    assert case_ids_in_history(hist) == ["9"]


@pytest.mark.parametrize("flag", ["0", "1"])
@pytest.mark.parametrize("hist", BAD_HISTORIES)
def test_orchestrator_handle_never_raises(monkeypatch, flag, hist):
    monkeypatch.setenv("USE_STRUCTURED_PLAN", flag)
    plan = (
        json.dumps([{"agent": "case", "task": "update the case"}])
        if flag == "1"
        else "case: update the case"
    )
    llm = _Llm([plan, "VALID", "VALID"])
    agent = _Agent()
    orch = OrchestratorGraph(llm=llm, agents={"compliance": _Agent(), "case": agent})
    res = orch.handle("update the case", history=hist)
    assert isinstance(res.answer, str)


@pytest.mark.parametrize("hist", BAD_HISTORIES)
def test_bare_followup_never_raises(hist):
    orch = OrchestratorGraph(llm=_Llm(["VALID"]), agents={"compliance": _Agent()})
    assert isinstance(orch.handle("why?", history=hist).answer, str)


@pytest.mark.parametrize("hist", BAD_HISTORIES)
def test_planner_and_verifier_handle_never_raise(hist):
    p = PlannerGraph(llm=_Llm(["compliance: x"]), available_agents=["compliance"])
    assert p.handle("x", history=hist).subtasks
    v = VerifierGraph(llm=_Llm(["VALID"]), available_agents=["compliance"])
    v.handle("x", [{"agent": "compliance", "task": "x"}], history=hist)


def test_orchestrator_uses_valid_entries_among_bad_ones():
    llm = _Llm(["compliance: x", "VALID"])
    orch = OrchestratorGraph(llm=llm, agents={"compliance": _Agent()})
    orch.handle("what about it", history=["junk", None, GOOD])
    assert "Assistant: a" in llm.calls[0]
