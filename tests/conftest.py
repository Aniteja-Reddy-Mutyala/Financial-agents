import sys
import types
from contextlib import contextmanager
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parent.parent / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


@pytest.fixture(autouse=True)
def _no_real_sleep_during_tests(monkeypatch):
    """retry_utils.retry_with_backoff sleeps between retries — every
    *Unavailable-on-failure test now exercises that retry loop (see
    test_retry_utils.py for dedicated coverage of the loop itself), so
    without this the whole suite would pick up several real seconds of
    sleep per failure test. Only the sleep is faked; retry counting and
    backoff math run for real in test_retry_utils.py."""
    monkeypatch.setattr("retry_utils.time.sleep", lambda *a, **kw: None)


@pytest.fixture(autouse=True)
def _safety_classifier_off_by_default(monkeypatch):
    """The planner's model-based safety classifier (safety_classifier.py)
    makes one extra llm.chat() call for plans with a write agent. Most
    tests script an ordered list of fake replies (plan, VALID, composed),
    so that extra call would consume one; they run with the classifier off.
    tests/test_safety_classifier.py turns it back on explicitly."""
    monkeypatch.setenv("SAFETY_CLASSIFIER", "0")


@pytest.fixture(autouse=True)
def _planner_uses_shared_llm_by_default(monkeypatch):
    """The Planner auto-selects Haiku when ANTHROPIC_API_KEY is set
    (planner_agent.default_planner_llm). Tests must never build a real
    provider because of a developer's env, so they keep the shared llm;
    tests/test_planner_llm.py sets the variables it needs explicitly."""
    monkeypatch.setenv("PLANNER_PROVIDER", "same")


class _FakeLangfuseSpan:
    """Stands in for the object `langfuse.start_as_current_observation()`
    yields — just enough of its interface (`.update(output=...)`) for
    agent_common.traced_invocation()/traced_generation() to use. `model`
    is recorded on open (only `traced_generation()` passes it; the plain
    `as_type="span"` call `traced_invocation()` uses does not)."""

    def __init__(self, calls, as_type, name, input_data, model=None):
        self.calls = calls
        self.name = name
        self.input = input_data
        self.calls.append(
            {"type": "span_open", "as_type": as_type, "name": name, "input": input_data, "model": model}
        )

    def update(self, *, output=None, usage_details=None, **kwargs):
        self.calls.append({"type": "span_update", "output": output, "usage_details": usage_details})


class _FakeLangfuseClient:
    """Stands in for `langfuse.get_client()`'s return value — same
    `start_as_current_observation`/`flush`/`get_current_observation_id`
    interface, no network. `depth` is a shared (not per-instance) list
    so nested `get_client()` calls — exactly what
    `traced_invocation()` does when an agent dispatches into another
    agent — see the same "already inside an active observation" state
    agent_common.traced_invocation() branches on."""

    def __init__(self, calls, depth):
        self.calls = calls
        self._depth = depth

    @contextmanager
    def start_as_current_observation(self, *, as_type, name, input=None, model=None, **kwargs):
        self._depth[0] += 1
        try:
            yield _FakeLangfuseSpan(self.calls, as_type, name, input, model=model)
        finally:
            self._depth[0] -= 1

    def get_current_observation_id(self):
        return f"fake-observation-{self._depth[0]}" if self._depth[0] > 0 else None

    def flush(self):
        self.calls.append({"type": "flush"})


@pytest.fixture
def fake_langfuse(monkeypatch):
    """Installs a fake `langfuse` package (an opt-in extra not
    necessarily installed in every test env) covering the Python SDK v5
    API surface this project's Langfuse integration uses:
    `langfuse.langchain.CallbackHandler`, `langfuse.get_client()`
    (`.start_as_current_observation()`/`.flush()`), and
    `langfuse.propagate_attributes()`. Returns a namespace with
    `handler_cls` (for isinstance checks) and `calls` — every span
    open/update/propagate/flush call, in order — so a test can assert
    on what agent_common.traced_invocation()/flush_langfuse() actually
    did, not just that they didn't crash."""
    calls = []
    depth = [0]

    class _FakeCallbackHandler:
        def __init__(self, **kwargs):
            pass

    langchain_module = types.ModuleType("langfuse.langchain")
    langchain_module.CallbackHandler = _FakeCallbackHandler

    @contextmanager
    def _propagate_attributes(*, trace_name=None, tags=None, **kwargs):
        calls.append({"type": "propagate_attributes", "trace_name": trace_name, "tags": tags})
        yield

    langfuse_module = types.ModuleType("langfuse")
    langfuse_module.langchain = langchain_module
    langfuse_module.get_client = lambda: _FakeLangfuseClient(calls, depth)
    langfuse_module.propagate_attributes = _propagate_attributes

    monkeypatch.setitem(sys.modules, "langfuse", langfuse_module)
    monkeypatch.setitem(sys.modules, "langfuse.langchain", langchain_module)

    return types.SimpleNamespace(handler_cls=_FakeCallbackHandler, calls=calls)


@pytest.fixture(autouse=True)
def _structuring_intent_off_by_default(monkeypatch):
    """The model-based structuring intent check (structuring_intent.py) makes one extra llm.chat() call for
    on-topic queries the regex guard misses. Tests run with it off unless they opt in explicitly
    (tests/test_structuring_intent.py); a developer's STRUCTURING_INTENT env var must not leak in."""
    monkeypatch.setenv("STRUCTURING_INTENT", "0")


@pytest.fixture(autouse=True)
def _structured_plan_off_by_default(monkeypatch):
    """USE_STRUCTURED_PLAN switches plan_node/dispatch_node to a JSON plan and
    skips the free-text regex helpers. Most tests script free-text planner
    replies and test those helpers, so they run with the flag off whatever
    the developer's shell has set; tests/test_structured_plan_integration.py
    and test_subtask_schema.py turn it on explicitly."""
    monkeypatch.setenv("USE_STRUCTURED_PLAN", "0")
