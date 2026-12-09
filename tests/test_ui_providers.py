"""Offline tests for src/ui_providers.py (no network, no real LLM calls)."""
import os

import pytest

import ui_providers as up
from orchestrator_agent import SIMULATION_AGENTS


@pytest.fixture
def fake_providers(monkeypatch):
    class Fake:
        def __init__(self, tag):
            self.tag = tag

    class FakeAnth(Fake):
        model_id = "claude-haiku-5-5"
        def __init__(self, *a, **k):
            super().__init__("anthropic")

    class FakeBed(Fake):
        model_id = "nova"
        def __init__(self, *a, **k):
            super().__init__("bedrock")

    import anthropic_llm, bedrock_llm
    monkeypatch.setattr(anthropic_llm, "AnthropicSummarizer", FakeAnth)
    monkeypatch.setattr(bedrock_llm, "BedrockSummarizer", FakeBed)
    import agent_common
    monkeypatch.setattr(agent_common, "AnthropicSummarizer", FakeAnth)
    monkeypatch.setattr(agent_common, "BedrockSummarizer", FakeBed)
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    monkeypatch.delenv("SUBAGENT_PROVIDER", raising=False)


def test_anthropic_mode_maps_models_and_restores_env(fake_providers):
    orch = up.build_orchestrator(up.MODE_ANTHROPIC)
    assert orch.llm.tag == "anthropic"
    for name in SIMULATION_AGENTS:
        assert orch.agents[name].llm.tag == "bedrock"
    for name in ("compliance", "research", "email", "document"):
        assert orch.agents[name].llm.tag == "anthropic"
    assert "LLM_PROVIDER" not in os.environ


def test_anthropic_mode_restores_previous_env(fake_providers, monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "groq")
    up.build_orchestrator(up.MODE_ANTHROPIC)
    assert os.environ["LLM_PROVIDER"] == "groq"


def test_caption_lists_models_from_constants():
    cap = up.anthropic_mapping_caption()
    assert up.ANTHROPIC_MODEL in cap and up.BEDROCK_MODEL in cap
    for name in SIMULATION_AGENTS:
        assert name in cap


def test_anthropic_available(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    assert up.anthropic_available() is False


def test_labels_cover_modes():
    assert set(up.MODE_LABELS) == {up.MODE_GROQ, up.MODE_BEDROCK, up.MODE_ANTHROPIC}


def test_cost_caption_names_the_provider_in_use():
    anth = up.cost_caption(up.MODE_ANTHROPIC)
    assert "Anthropic" in anth and "Groq" not in anth and "Bedrock" in anth
    bed = up.cost_caption(up.MODE_BEDROCK)
    assert "AWS" in bed and "Groq" not in bed
    grq = up.cost_caption(up.MODE_GROQ)
    assert "Groq" in grq
    assert up.cost_caption("nonsense") == grq
