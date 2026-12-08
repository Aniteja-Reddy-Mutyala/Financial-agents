"""default_planner_llm(): which LLM the Planner routes with when none is
passed. No network: summarizers construct lazily, nothing is called."""
import pytest

from orchestrator_agent import OrchestratorGraph
from planner_agent import PlannerGraph, default_planner_llm


class _Shared:
    model_id = "shared-model"


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for var in ("PLANNER_PROVIDER", "PLANNER_MODEL_ID", "LLM_PROVIDER", "ANTHROPIC_API_KEY", "PLANNER_REASONING_EFFORT", "ANTHROPIC_REASONING_EFFORT", "VERIFIER_REASONING_EFFORT"):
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


# --- per-agent reasoning: Planner thinking OFF on Haiku 5.5 only ---


class _Msgs:
    def __init__(self):
        self.kwargs = None

    def create(self, **kwargs):
        from types import SimpleNamespace as NS

        self.kwargs = kwargs
        return NS(
            content=[NS(type="text", text="compliance: q")],
            stop_reason="end_turn",
            usage=NS(input_tokens=1, output_tokens=1),
        )


class _Client:
    def __init__(self):
        self.messages = _Msgs()


def _request(llm):
    """Run one .chat() through a fake client and return the request kwargs."""
    llm.api_key = "k"
    llm._client = _Client()
    llm.chat("sys", "user")
    return llm._client.messages.kwargs


def _planner_llm(monkeypatch, model=None):
    monkeypatch.setenv("PLANNER_PROVIDER", "anthropic")
    if model:
        monkeypatch.setenv("PLANNER_MODEL_ID", model)
    return default_planner_llm(_Shared())


def test_planner_haiku_request_disables_thinking_by_default(monkeypatch):
    kwargs = _request(_planner_llm(monkeypatch))
    assert kwargs["model"] == "claude-haiku-5-5"
    assert kwargs["thinking"] == {"type": "disabled"}
    assert "output_config" not in kwargs and kwargs["max_tokens"] == 1200


def test_planner_auto_selected_haiku_also_disables_thinking(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    assert _request(default_planner_llm(_Shared()))["thinking"] == {"type": "disabled"}


@pytest.mark.parametrize("value", ["default", "bogus"])
def test_planner_env_default_restores_the_old_request(monkeypatch, value):
    monkeypatch.setenv("PLANNER_REASONING_EFFORT", value)
    kwargs = _request(_planner_llm(monkeypatch))
    assert "thinking" not in kwargs and "output_config" not in kwargs


@pytest.mark.parametrize("level", ["low", "medium", "high"])
def test_planner_env_level_sets_effort(monkeypatch, level):
    monkeypatch.setenv("PLANNER_REASONING_EFFORT", level.upper())
    kwargs = _request(_planner_llm(monkeypatch))
    assert kwargs["output_config"] == {"effort": level} and "thinking" not in kwargs


def test_planner_env_off_beats_global_wrapper_env(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_REASONING_EFFORT", "high")
    assert _request(_planner_llm(monkeypatch))["thinking"] == {"type": "disabled"}


def test_planner_non_haiku_model_keeps_the_default_request(monkeypatch):
    kwargs = _request(_planner_llm(monkeypatch, "claude-sonnet-5-5"))
    assert kwargs["model"] == "claude-sonnet-5-5"
    assert "thinking" not in kwargs and "output_config" not in kwargs


def test_planner_non_haiku_model_honours_an_explicit_env(monkeypatch):
    monkeypatch.setenv("PLANNER_REASONING_EFFORT", "off")
    kwargs = _request(_planner_llm(monkeypatch, "claude-sonnet-5-5"))
    assert kwargs["thinking"] == {"type": "disabled"}


def test_explicit_anthropic_llm_is_never_modified(monkeypatch):
    from anthropic_llm import AnthropicSummarizer

    monkeypatch.setenv("PLANNER_PROVIDER", "anthropic")
    mine = AnthropicSummarizer(model_id="claude-haiku-5-5")
    assert PlannerGraph(llm=mine).llm is mine
    assert mine.reasoning_effort is None
    assert "thinking" not in _request(mine)


def test_shared_default_llm_and_verifier_requests_carry_no_thinking_parameter(monkeypatch):
    """Other agents and the Verifier use the shared wrapper unchanged: no
    thinking parameter, i.e. Haiku 5.5's own adaptive medium thinking."""
    from agent_common import default_llm
    from verifier_agent import VerifierGraph

    monkeypatch.setenv("LLM_PROVIDER", "anthropic")
    shared = default_llm()
    assert shared.model_id == "claude-haiku-5-5"  # the Anthropic default
    assert shared.reasoning_effort is None
    kwargs = _request(shared)
    assert "thinking" not in kwargs and "output_config" not in kwargs
    # The Verifier gets its own thinking-off copy; the shared llm is untouched.
    verifier = VerifierGraph(llm=shared)
    assert verifier.llm is not shared and shared.reasoning_effort is None
    assert _request(verifier.llm)["thinking"] == {"type": "disabled"}


def test_planner_default_does_not_touch_the_shared_llm(monkeypatch):
    from anthropic_llm import AnthropicSummarizer

    shared = AnthropicSummarizer(model_id="claude-haiku-5-5")
    planner = _planner_llm(monkeypatch)
    assert planner is not shared and shared.reasoning_effort is None
    assert planner.reasoning_effort == "off"


# --- LLM_PROVIDER set: the shared Haiku client gets a private thinking-off copy ---


def _shared_anthropic(model_id="claude-haiku-5-5"):
    from anthropic_llm import AnthropicSummarizer

    return AnthropicSummarizer(model_id=model_id, api_key="fake-key-not-used")


def test_llm_provider_set_gives_haiku_planner_a_private_thinking_off_copy(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "anthropic")
    shared = _shared_anthropic()
    llm = default_planner_llm(shared)
    assert llm is not shared and llm.reasoning_effort == "off"
    assert shared.reasoning_effort is None  # shared client never mutated
    assert llm.usage_totals is shared.usage_totals  # cost accounting stays whole
    assert llm.model_id == shared.model_id and llm.api_key == shared.api_key
    assert _request(llm)["thinking"] == {"type": "disabled"}
    assert "thinking" not in _request(shared)


@pytest.mark.parametrize("level", ["low", "high"])
def test_planner_reasoning_env_override_applies_to_shared_copy(monkeypatch, level):
    monkeypatch.setenv("LLM_PROVIDER", "anthropic")
    monkeypatch.setenv("PLANNER_REASONING_EFFORT", level)
    assert _request(default_planner_llm(_shared_anthropic()))["output_config"] == {"effort": level}


def test_planner_reasoning_default_restores_old_request_on_shared_llm(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "anthropic")
    monkeypatch.setenv("PLANNER_REASONING_EFFORT", "default")
    shared = _shared_anthropic()
    assert default_planner_llm(shared) is shared


def test_non_haiku_and_other_providers_unchanged_with_llm_provider(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "anthropic")
    sonnet = _shared_anthropic("claude-sonnet-5-5")
    assert default_planner_llm(sonnet) is sonnet
    other = _Shared()
    other.model_id = "claude-haiku-5-5"
    assert default_planner_llm(other) is other


def test_planner_provider_same_and_explicit_llm_untouched_with_llm_provider(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "anthropic")
    monkeypatch.setenv("PLANNER_PROVIDER", "same")
    shared = _shared_anthropic()
    assert default_planner_llm(shared) is shared
    assert PlannerGraph(llm=shared).llm is shared


# --- Verifier per-agent reasoning (opt-in; default leaves the llm alone) ---


def _verifier_request(monkeypatch, env=None, **ctor):
    from anthropic_llm import AnthropicSummarizer
    from verifier_agent import VerifierGraph

    if env is not None:
        monkeypatch.setenv("VERIFIER_REASONING_EFFORT", env)
    shared = AnthropicSummarizer(model_id="claude-haiku-5-5")
    v = VerifierGraph(llm=shared, **ctor)
    assert shared.reasoning_effort is None  # shared llm never mutated
    return shared, v.llm, _request(v.llm)


@pytest.mark.parametrize("env", ["default", "bogus"])
def test_verifier_default_keeps_the_shared_llm_and_sends_no_thinking(monkeypatch, env):
    shared, used, kwargs = _verifier_request(monkeypatch, env)
    assert used is shared and "thinking" not in kwargs and "output_config" not in kwargs


def test_verifier_unset_is_off_for_haiku_via_a_private_copy(monkeypatch):
    shared, used, kwargs = _verifier_request(monkeypatch)
    assert used is not shared and used.reasoning_effort == "off"
    assert kwargs["thinking"] == {"type": "disabled"}


def test_verifier_unset_leaves_other_anthropic_models_unchanged(monkeypatch):
    from anthropic_llm import AnthropicSummarizer
    from verifier_agent import VerifierGraph

    shared = AnthropicSummarizer(model_id="claude-sonnet-5-5")
    assert VerifierGraph(llm=shared).llm is shared


def test_verifier_env_off_uses_a_private_copy(monkeypatch):
    shared, used, kwargs = _verifier_request(monkeypatch, "off")
    assert used is not shared and used.model_id == shared.model_id
    assert kwargs["thinking"] == {"type": "disabled"}


@pytest.mark.parametrize("level", ["low", "medium", "high"])
def test_verifier_ctor_level_beats_env(monkeypatch, level):
    _, _, kwargs = _verifier_request(monkeypatch, "off", reasoning_effort=level)
    assert kwargs["output_config"] == {"effort": level}


def test_verifier_effort_ignored_for_non_anthropic_llm(monkeypatch):
    from verifier_agent import VerifierGraph

    monkeypatch.setenv("VERIFIER_REASONING_EFFORT", "off")
    shared = _Shared()
    assert VerifierGraph(llm=shared).llm is shared
