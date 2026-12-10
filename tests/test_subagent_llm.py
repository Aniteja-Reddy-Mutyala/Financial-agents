"""default_subagent_llm: every agent shares the Orchestrator's llm by default
(Haiku under LLM_PROVIDER=anthropic); SUBAGENT_PROVIDER is an explicit opt-in
that moves only calendar/case/notification (bedrock = Amazon Nova Micro). No
AWS/API calls (clients are lazy, nothing is invoked)."""

import pytest

from anthropic_llm import AnthropicSummarizer
from bedrock_llm import BedrockSummarizer
from orchestrator_agent import SIMULATION_AGENTS, OrchestratorGraph, default_subagent_llm


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for var in ("SUBAGENT_PROVIDER", "LLM_PROVIDER", "PLANNER_PROVIDER"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")


def test_unset_provider_keeps_the_shared_llm(monkeypatch):
    shared = object()
    assert default_subagent_llm(shared) is shared
    monkeypatch.setenv("LLM_PROVIDER", "groq")
    assert default_subagent_llm(shared) is shared


def test_anthropic_provider_unset_subagent_keeps_shared(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "anthropic")
    shared = AnthropicSummarizer()
    assert default_subagent_llm(shared) is shared


def test_explicit_bedrock_opt_in_gives_nova_micro(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "anthropic")
    monkeypatch.setenv("SUBAGENT_PROVIDER", "bedrock")
    llm = default_subagent_llm(AnthropicSummarizer())
    assert isinstance(llm, BedrockSummarizer) and llm.model_id == "amazon.nova-micro-v1:0"


def test_explicit_llm_is_never_replaced(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "anthropic")
    shared = AnthropicSummarizer()
    assert default_subagent_llm(shared, explicit=True) is shared


@pytest.mark.parametrize("value", ["same", "shared", "off", "bogus"])
def test_same_or_unknown_value_keeps_shared(monkeypatch, value):
    monkeypatch.setenv("LLM_PROVIDER", "anthropic")
    monkeypatch.setenv("SUBAGENT_PROVIDER", value)
    shared = AnthropicSummarizer()
    assert default_subagent_llm(shared) is shared


def test_explicit_subagent_provider_without_llm_provider(monkeypatch):
    monkeypatch.setenv("SUBAGENT_PROVIDER", "bedrock")
    assert isinstance(default_subagent_llm(object()), BedrockSummarizer)


def test_construction_failure_falls_back_to_shared(monkeypatch):
    import bedrock_llm

    def boom(*a, **k):
        raise RuntimeError("no boto3")

    monkeypatch.setenv("LLM_PROVIDER", "anthropic")
    monkeypatch.setenv("SUBAGENT_PROVIDER", "bedrock")
    monkeypatch.setattr(bedrock_llm, "BedrockSummarizer", boom)
    shared = AnthropicSummarizer()
    assert default_subagent_llm(shared) is shared


def _llm_of(agent):
    return agent.llm


def test_simulation_agents_are_calendar_case_notification_only():
    assert SIMULATION_AGENTS == ("calendar", "case", "notification")


def test_orchestrator_default_gives_every_agent_the_shared_haiku(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "anthropic")
    orch = OrchestratorGraph()
    assert isinstance(orch.llm, AnthropicSummarizer)
    for name, agent in orch.agents.items():
        assert _llm_of(agent) is orch.llm, name


def test_orchestrator_bedrock_opt_in_moves_only_the_simulation_agents(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "anthropic")
    monkeypatch.setenv("SUBAGENT_PROVIDER", "bedrock")
    orch = OrchestratorGraph()
    for name in SIMULATION_AGENTS:
        assert isinstance(_llm_of(orch.agents[name]), BedrockSummarizer), name
    for name in ("compliance", "research", "email", "document"):
        assert isinstance(_llm_of(orch.agents[name]), AnthropicSummarizer), name
    assert isinstance(orch.llm, AnthropicSummarizer)


def test_orchestrator_bedrock_opt_in_with_construction_failure_uses_shared(monkeypatch):
    import bedrock_llm

    def boom(*a, **k):
        raise RuntimeError("no boto3")

    monkeypatch.setenv("LLM_PROVIDER", "anthropic")
    monkeypatch.setenv("SUBAGENT_PROVIDER", "bedrock")
    monkeypatch.setattr(bedrock_llm, "BedrockSummarizer", boom)
    orch = OrchestratorGraph()
    for name, agent in orch.agents.items():
        assert _llm_of(agent) is orch.llm, name


def test_orchestrator_with_explicit_llm_passes_it_to_every_agent(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "anthropic")
    monkeypatch.setenv("SUBAGENT_PROVIDER", "bedrock")  # still ignored: explicit llm= wins
    explicit = AnthropicSummarizer()
    orch = OrchestratorGraph(llm=explicit)
    for name, agent in orch.agents.items():
        assert _llm_of(agent) is explicit, name


def test_orchestrator_default_unchanged_without_anthropic(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "bedrock")
    orch = OrchestratorGraph()
    for name, agent in orch.agents.items():
        assert isinstance(_llm_of(agent), BedrockSummarizer), name
