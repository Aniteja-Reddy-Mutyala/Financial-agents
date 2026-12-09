"""Free checks on the ecosystem routing-eval harness (eval/
generate_ecosystem_dataset.py + eval/run_ecosystem_eval.py): dataset
integrity (every agent in the roster covered, valid labels, committed
JSON in sync with the generator) and the runner's never-raise scoring
with fake planner/verifier. No LLM/network calls.
"""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

EVAL = Path(__file__).resolve().parent.parent / "eval"
sys.path.insert(0, str(EVAL))

import generate_ecosystem_dataset as gen  # noqa: E402
import run_ecosystem_eval as runner  # noqa: E402
from planner_agent import DEFAULT_AVAILABLE_AGENTS, NONE_AGENT  # noqa: E402

VALID = set(DEFAULT_AVAILABLE_AGENTS) | {NONE_AGENT}


def test_committed_dataset_matches_generator():
    assert json.loads(gen.OUT_PATH.read_text()) == gen.build_dataset()


def test_labels_are_valid_and_none_is_exclusive():
    for c in gen.build_dataset():
        assert c["expected_agents"] and set(c["expected_agents"]) <= VALID
        if NONE_AGENT in c["expected_agents"]:
            assert c["expected_agents"] == [NONE_AGENT]


def test_every_roster_agent_has_a_happy_path_case_and_failure_categories_exist():
    data = gen.build_dataset()
    for agent in set(DEFAULT_AVAILABLE_AGENTS) - {"help"}:  # help has its own routing check, not part of this dataset
        assert any(c["category"] == f"happy:{agent}" for c in data), agent
    cats = {c["category"].split(":")[0] for c in data}
    assert {"multipart", "vague-later-subtask", "non-request", "out-of-domain"} <= cats


def test_case_ids_and_queries_are_unique():
    data = gen.build_dataset()
    assert len({c["case_id"] for c in data}) == len(data)
    assert len({(c["query"], tuple(c["expected_agents"])) for c in data}) == len(data)


class _Planner:
    def __init__(self, agents, fallback=False, exc=None):
        self.agents, self.fallback, self.exc = agents, fallback, exc

    def handle(self, q):
        if self.exc:
            raise self.exc
        return SimpleNamespace(subtasks=[{"agent": a, "task": q} for a in self.agents], used_fallback=self.fallback)


CASE = {"case_id": 0, "category": "happy:email", "query": "q", "expected_agents": ["email"]}


def test_score_case_correct_and_incorrect():
    assert runner.score_case(CASE, _Planner(["email"]))["routing_correct"] is True
    assert runner.score_case(CASE, _Planner(["case"]))["routing_correct"] is False


def test_score_case_planner_exception_is_recorded_not_raised():
    row = runner.score_case(CASE, _Planner([], exc=RuntimeError("boom")))
    assert "boom" in row["error"]


def test_score_case_verifier_exception_and_verdict_recorded():
    class V:
        def handle(self, q, s):
            return SimpleNamespace(valid=False, feedback="nope")

    row = runner.score_case(CASE, _Planner(["email"]), V())
    assert row["verifier_valid"] is False and row["verifier_feedback"] == "nope"

    class Boom:
        def handle(self, q, s):
            raise RuntimeError("v down")

    assert "v down" in runner.score_case(CASE, _Planner(["email"]), Boom())["error"]


def test_summarize_handles_all_errored_and_empty(capsys):
    runner.summarize([])
    runner.summarize([{"case_id": 0, "category": "x", "query": "q", "expected_agents": ["email"], "error": "e"}])
    assert "0 scored" in capsys.readouterr().out
