"""default_planner_llm(): which LLM the Planner routes with when none is
passed. No network: summarizers construct lazily, nothing is called."""
import pytest

from orchestrator_agent import OrchestratorGraph
from planner_agent import PlannerGraph, default_planner_llm


class _Shared:
    model_id = "shared-model"


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for var in ("PLANNER_PROVIDER", "PLANNER_MODEL_ID", "LLM_PROVIDER", "ANTHROPIC_API_KEY"):
        monkeypatch.delenv(var, raising=False)


def test_auto_uses_haiku_when_anthropic_key_is_set(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    shared = _Shared()
    llm = default_planner_llm(shared)
    assert type(llm).__name__ == "AnthropicSummarizer"
    assert llm.model_id == "claude-haiku-5-5"


def test_auto_keeps_shared_llm_without_a_key():
    shared = _Shared()
    assert default_planner_llm(shared) is shared


def test_auto_keeps_shared_llm_when_llm_provider_is_set_explicitly(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    monkeypatch.setenv("LLM_PROVIDER", "groq")
    shared = _Shared()
    assert default_planner_llm(shared) is shared


def test_auto_keeps_shared_llm_when_the_anthropic_package_is_missing(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    monkeypatch.setattr("planner_agent.importlib.util.find_spec", lambda name: None)
    shared = _Shared()
    assert default_planner_llm(shared) is shared


@pytest.mark.parametrize("value", ["same", "SHARED", "off"])
def test_same_keeps_shared_llm_even_with_a_key(monkeypatch, value):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    monkeypatch.setenv("PLANNER_PROVIDER", value)
    shared = _Shared()
    assert default_planner_llm(shared) is shared


def test_explicit_provider_and_model_override(monkeypatch):
    monkeypatch.setenv("PLANNER_PROVIDER", "openai")
    assert type(default_planner_llm(_Shared())).__name__ == "OpenAISummarizer"
    assert default_planner_llm(_Shared()).model_id == "gpt-4.1-mini"
    monkeypatch.setenv("PLANNER_PROVIDER", "bedrock")
    monkeypatch.setenv("PLANNER_MODEL_ID", "us.amazon.nova-pro-v1:0")
    llm = default_planner_llm(_Shared())
    assert type(llm).__name__ == "BedrockSummarizer"
    assert llm.model_id == "us.amazon.nova-pro-v1:0"


def test_unknown_provider_falls_back_instead_of_raising(monkeypatch):
    monkeypatch.setenv("PLANNER_PROVIDER", "nonsense")
    shared = _Shared()
    assert default_planner_llm(shared) is shared


def test_standalone_planner_uses_the_planner_default(monkeypatch):
    monkeypatch.setenv("PLANNER_PROVIDER", "anthropic")
    assert PlannerGraph().llm.model_id == "claude-haiku-5-5"


def test_explicit_llm_is_never_replaced(monkeypatch):
    monkeypatch.setenv("PLANNER_PROVIDER", "anthropic")
    shared = _Shared()
    assert PlannerGraph(llm=shared).llm is shared


def test_orchestrator_with_default_llm_routes_with_haiku_but_keeps_other_agents(monkeypatch):
    monkeypatch.setenv("PLANNER_PROVIDER", "anthropic")
    orch = OrchestratorGraph(agents={"compliance": object()})
    assert orch.planner.llm.model_id == "claude-haiku-5-5"
    assert orch.llm.model_id != "claude-haiku-5-5"  # shared provider unchanged


def test_orchestrator_with_an_explicit_llm_keeps_it_for_the_planner(monkeypatch):
    monkeypatch.setenv("PLANNER_PROVIDER", "anthropic")
    shared = _Shared()
    orch = OrchestratorGraph(llm=shared, agents={"compliance": object()})
    assert orch.planner.llm is shared
