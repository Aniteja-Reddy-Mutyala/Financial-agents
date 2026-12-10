"""Issue #89: "tell me about yourself" is a question about the assistant -> Help agent.

The Planner may tag such a part `none_kind: about_assistant` with an exact quote;
code validates the quote and turns it into a help subtask (never a none part).
Malformed/invented/no-help-agent cases keep the old none behaviour. Both planner
paths (free-text and USE_STRUCTURED_PLAN). Fake LLM/agents: no network, no cost.
"""
import json
from types import SimpleNamespace

import pytest

import scope_parts
from orchestrator_agent import OrchestratorGraph
from planner_agent import _parse_plan_ex
from subtask_schema import parse_structured_plan_ex

AVAIL = {"compliance", "help"}
MIXED = "Tell me about yourself and what is the CTR threshold?"
QUOTE = "Tell me about yourself"

PARSERS = pytest.mark.parametrize("parse", ["free", "structured"])


def _run(parse, kind, quote, query, extra_steps=(), avail=AVAIL):
    """-> (subtasks, declined) for one none part of `kind`/`quote` plus real steps."""
    if parse == "free":
        lines = [f"none: {kind} | {quote} | reason"] + [f"{a}: {t}" for a, t in extra_steps]
        return _parse_plan_ex("\n".join(lines), avail, query)
    items = [{"agent": "none", "quote": quote, "none_kind": kind, "task": "reason"}]
    items += [{"agent": a, "task": t, "content_source": {"kind": "self"}} for a, t in extra_steps]
    subtasks, _err, declined = parse_structured_plan_ex(json.dumps(items), avail, query)
    return subtasks, declined


@PARSERS
def test_valid_about_assistant_becomes_a_help_subtask_with_the_users_quote(parse):
    subtasks, declined = _run(parse, "about_assistant", "tell me about  yourself", "Tell me about yourself")
    assert [s["agent"] for s in subtasks] == ["help"]
    assert subtasks[0]["task"] == "tell me about yourself" and declined == []


@PARSERS
def test_mixed_message_keeps_the_in_scope_half(parse):
    subtasks, _ = _run(parse, "about_assistant", QUOTE, MIXED, [("compliance", "what is the CTR threshold?")])
    assert sorted(s["agent"] for s in subtasks) == ["compliance", "help"]


def test_about_part_plus_off_topic_part_keeps_help_and_declines_the_rest_free_text():
    q = "who are you? also a pasta recipe"
    raw = "none: about_assistant | who are you? | r\nnone: out_of_scope | a pasta recipe | r"
    subtasks, declined = _parse_plan_ex(raw, AVAIL, q)
    assert [s["agent"] for s in subtasks] == ["help"] and declined == [{"quote": "a pasta recipe"}]


def test_about_part_plus_off_topic_part_keeps_help_and_declines_the_rest_structured():
    q = "who are you? also a pasta recipe"
    raw = json.dumps([
        {"agent": "none", "quote": "who are you?", "none_kind": "about_assistant", "task": "r"},
        {"agent": "none", "quote": "a pasta recipe", "none_kind": "out_of_scope", "task": "r"},
    ])
    subtasks, _err, declined = parse_structured_plan_ex(raw, AVAIL, q)
    assert [s["agent"] for s in subtasks] == ["help"] and declined == [{"quote": "a pasta recipe"}]


@PARSERS
@pytest.mark.parametrize("kind,quote", [
    ("about_assistant", "something the user never said"),  # invented quote
    ("about_assistant", ""),  # missing quote
    ("about_the_assistant", "tell me about yourself"),  # unknown kind
    ("", "tell me about yourself"),  # missing kind
])
def test_malformed_or_invented_about_part_keeps_the_old_none_plan(parse, kind, quote):
    subtasks, declined = _run(parse, kind, quote, "tell me about yourself")
    assert [s["agent"] for s in subtasks] == ["none"] and declined == []


@PARSERS
def test_without_a_help_agent_in_the_roster_it_stays_none(parse):
    subtasks, _ = _run(parse, "about_assistant", QUOTE, MIXED, avail={"compliance"})
    assert [s["agent"] for s in subtasks] == ["none"]


@PARSERS
def test_an_existing_help_line_is_not_duplicated(parse):
    subtasks, _ = _run(parse, "about_assistant", QUOTE, MIXED, [("help", "who are you")])
    assert [s["agent"] for s in subtasks] == ["help"]


def test_about_assistant_subtask_never_raises_on_junk():
    assert scope_parts.about_assistant_subtask(object(), object(), None, None) is None
    assert scope_parts.ABOUT_ASSISTANT not in scope_parts.NONE_KINDS


@pytest.mark.parametrize("structured", ["0", "1"])
def test_orchestrator_dispatches_the_help_agent_for_tell_me_about_yourself(monkeypatch, structured):
    monkeypatch.setenv("USE_STRUCTURED_PLAN", structured)
    if structured == "1":
        reply = json.dumps([{"agent": "none", "quote": "tell me about yourself", "none_kind": "about_assistant", "task": "r"}])
    else:
        reply = "none: about_assistant | tell me about yourself | r"

    class LLM:
        model_id = "fake"

        def chat(self, system, user):
            return reply

    class Agent:
        def __init__(self):
            self.calls = []

        def handle(self, query, **kw):
            self.calls.append(query)
            return SimpleNamespace(answer="I am a compliance assistant.", trace=[])

    help_agent = Agent()
    out = OrchestratorGraph(llm=LLM(), agents={"compliance": Agent(), "help": help_agent}).handle("tell me about yourself")
    assert help_agent.calls == ["tell me about yourself"]
    assert "compliance assistant" in out.answer and "not sure" not in out.answer
