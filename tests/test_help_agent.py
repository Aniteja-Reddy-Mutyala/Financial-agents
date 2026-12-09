"""HelpAgent plumbing + route registration. Fake index and fake chat LLM, no
network, never a real Retriever or OrchestratorGraph() with default agents."""
import pytest

import help_agent
import orchestrator_agent
import orchestrator_prompts
import structured_planner_prompts
from agent_common import STATUS_OK
from bedrock_llm import BedrockUnavailable
from groq_llm import GroqUnavailable
from help_agent import AGENT_BLURBS, MIN_SCORE, STATIC_HELP, HelpAgent
from help_index import HelpIndexUnavailable
from orchestrator_agent import INDEPENDENT_AGENTS, OrchestratorGraph
from planner_agent import AGENT_DISPLAY_NAMES, DEFAULT_AVAILABLE_AGENTS, PlannerGraph, roster_phrase


def _hit(source_id="case", score=0.6):
    return {"source_id": source_id, "title": f"{source_id} agent: how to use it", "text": f"How to use {source_id}. Example: open it.", "score": score}


class _Index:
    def __init__(self, hits=None, exc=None):
        self.hits, self.exc, self.queries = hits or [], exc, []

    def search(self, query, top_k=3):
        self.queries.append((query, top_k))
        if self.exc:
            raise self.exc
        return self.hits


class _LLM:
    model_id = "fake"

    def __init__(self, reply="Use the case agent. Example: open a case.", exc=None):
        self.reply, self.exc, self.calls = reply, exc, []

    def chat(self, system, user):
        self.calls.append((system, user))
        if self.exc:
            raise self.exc
        return self.reply


def _run(index, llm, q="how do I add a case"):
    return HelpAgent(llm=llm, index=index).handle(q)


# --- plumbing ---


def test_happy_path_one_llm_call_with_retrieved_docs():
    llm, idx = _LLM(), _Index([_hit("case"), _hit("overview", 0.4)])
    r = _run(idx, llm)
    assert r.answer == "Use the case agent. Example: open a case."
    assert r.status == STATUS_OK and any("case (0.60)" in t for t in r.trace)
    assert len(llm.calls) == 1
    system, user = llm.calls[0]
    assert help_agent.HELP_SYSTEM_PROMPT == system
    assert "How to use case." in user and "how do I add a case" in user


def test_docs_below_min_score_are_dropped_and_none_left_gives_static_overview():
    llm = _LLM()
    r = _run(_Index([_hit("case", MIN_SCORE - 0.01)]), llm)
    assert r.answer == STATIC_HELP and llm.calls == [] and r.status == STATUS_OK
    r2 = _run(_Index([_hit("case", 0.9), _hit("email", MIN_SCORE - 0.01)]), llm)
    assert "How to use email" not in llm.calls[0][1]


def test_handle_accepts_orchestrator_kwargs():
    r = HelpAgent(llm=_LLM(), index=_Index([_hit()])).handle("q", read_only=True, original_query="q")
    assert r.status == STATUS_OK


# --- every failure mode degrades, never raises ---


def test_index_missing_or_stale_gives_static_fallback_without_llm():
    llm = _LLM()
    r = _run(_Index(exc=HelpIndexUnavailable("not built")), llm)
    assert r.answer == STATIC_HELP and llm.calls == []
    assert any("not built" in t for t in r.trace)


def test_unexpected_index_error_gives_static_fallback():
    r = _run(_Index(exc=RuntimeError("boom")), _LLM())
    assert r.answer == STATIC_HELP


@pytest.mark.parametrize("exc", [BedrockUnavailable("x"), GroqUnavailable("x"), RuntimeError("x")])
def test_llm_down_returns_the_retrieved_doc_verbatim(exc):
    r = _run(_Index([_hit("email")]), _LLM(exc=exc))
    assert "How to use email. Example: open it." in r.answer and r.status == STATUS_OK


@pytest.mark.parametrize("reply", ["", "   ", None])
def test_empty_llm_reply_falls_back_to_the_doc(reply):
    r = _run(_Index([_hit("email")]), _LLM(reply=reply))
    assert "How to use email." in r.answer


def test_blank_query_gives_static_help():
    r = _run(_Index([]), _LLM(), q="   ")
    assert r.answer == STATIC_HELP


def test_default_llm_is_resolved_lazily_not_at_construction(monkeypatch):
    def boom():
        raise AssertionError("must not build an LLM at construction")

    monkeypatch.setattr(help_agent, "_default_llm", boom)
    HelpAgent(index=_Index())  # no raise


# --- static fallback is built from code and covers the roster ---


def test_static_help_covers_every_agent_but_help_itself():
    assert set(AGENT_BLURBS) == set(DEFAULT_AVAILABLE_AGENTS) - {"help"}
    for name, (what, example) in AGENT_BLURBS.items():
        assert name.capitalize() in STATIC_HELP and example in STATIC_HELP


# --- route registration stays in sync across the lists ---


def test_help_is_registered_everywhere():
    assert "help" in DEFAULT_AVAILABLE_AGENTS
    assert AGENT_DISPLAY_NAMES["help"] in roster_phrase()
    assert "help" in INDEPENDENT_AGENTS  # read-only: not skipped after an earlier failure
    for prompt in (orchestrator_prompts.PLANNER_SYSTEM_PROMPT, structured_planner_prompts.STRUCTURED_PLANNER_SYSTEM_PROMPT):
        assert "- help:" in prompt
        seg = prompt.split("- help:")[1].split("- none:")[0]
        assert "not for regulatory" in seg and "perform an action" in seg


def test_default_orchestrator_builds_a_help_agent_with_its_llm_and_no_network(monkeypatch):
    class _Stub:
        def __init__(self, llm=None):
            pass

    for name in ("ComplianceAgentGraph", "ResearchAgentGraph", "CalendarAgentGraph", "EmailAgentGraph",
                 "CaseAgentGraph", "NotificationAgentGraph", "DocumentAgentGraph"):
        monkeypatch.setattr(orchestrator_agent, name, _Stub)
    llm = _LLM()
    orch = OrchestratorGraph(llm=llm)
    assert isinstance(orch.agents["help"], HelpAgent) and orch.agents["help"].llm is llm
    assert set(orch.agents) == set(DEFAULT_AVAILABLE_AGENTS)
    assert llm.calls == []  # building it made no LLM call


def test_planner_can_route_to_help_and_orchestrator_dispatches_only_help():
    class _Other:
        called = 0

        def handle(self, q, **k):
            _Other.called += 1

    llm = _LLM(reply="help: how do I add a case")  # planner + verifier reuse this fake; help gets it too
    help_llm = _LLM(reply="Open one with a title.")
    agents = {"compliance": _Other(), "case": _Other(), "help": HelpAgent(llm=help_llm, index=_Index([_hit("case")]))}
    plan = PlannerGraph(llm=llm, available_agents=list(agents)).handle("how do I add a case")
    assert [s["agent"] for s in plan.subtasks] == ["help"]
    orch = OrchestratorGraph(llm=_LLM(reply="help: how do I add a case"), agents=agents)
    out = orch.handle("how do I add a case")
    assert "Open one with a title." in out.answer and _Other.called == 0
