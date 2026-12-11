"""eval/call_timeout.py: the per-call wall-clock guard the eval drivers install (a hung API call once stalled an eval run
for ~58 minutes). Free: mocked slow calls with tiny timeouts, no network."""
import importlib
import sys
import threading
import time
from pathlib import Path

import pytest

EVAL = Path(__file__).resolve().parent.parent / "eval"
if str(EVAL) not in sys.path:
    sys.path.insert(0, str(EVAL))

import call_timeout as ct  # noqa: E402


@pytest.fixture(autouse=True)
def _reset(monkeypatch):
    monkeypatch.delenv("EVAL_CALL_TIMEOUT", raising=False)
    for k in ct.STATS:
        ct.STATS[k] = 0


def test_fast_call_returns_value():
    assert ct.call_with_timeout(lambda a, b=1: a + b, 2, b=3, timeout=5) == 5
    assert ct.STATS == {"timeouts": 0, "retried_ok": 0, "gave_up": 0}


def test_callee_exception_passes_through_without_retry():
    calls = []

    def boom():
        calls.append(1)
        raise ValueError("bad")

    with pytest.raises(ValueError):
        ct.call_with_timeout(boom, timeout=5)
    assert len(calls) == 1


def test_hang_is_retried_once_then_raises():
    release = threading.Event()
    calls = []

    def hang():
        calls.append(1)
        release.wait(5)

    start = time.time()
    with pytest.raises(ct.EvalCallTimeout):
        ct.call_with_timeout(hang, timeout=0.05, label="x")
    release.set()
    assert len(calls) == 2  # first try + exactly one retry
    assert time.time() - start < 2
    assert ct.STATS["timeouts"] == 2 and ct.STATS["gave_up"] == 1


def test_first_try_hangs_second_succeeds():
    release = threading.Event()
    calls = []

    def flaky():
        calls.append(1)
        if len(calls) == 1:
            release.wait(5)
        return "ok"

    assert ct.call_with_timeout(flaky, timeout=0.05) == "ok"
    release.set()
    assert len(calls) == 2 and ct.STATS["retried_ok"] == 1


def test_timeout_env_override_and_bad_values(monkeypatch):
    assert ct.timeout_seconds() == 90.0
    monkeypatch.setenv("EVAL_CALL_TIMEOUT", "12.5")
    assert ct.timeout_seconds() == 12.5
    for bad in ("abc", "-3", " "):
        monkeypatch.setenv("EVAL_CALL_TIMEOUT", bad)
        assert ct.timeout_seconds() == 90.0
    monkeypatch.setenv("EVAL_CALL_TIMEOUT", "0")
    assert ct.timeout_seconds() == 0.0
    assert ct.call_with_timeout(lambda: "direct") == "direct"  # 0 = guard off


def test_env_timeout_is_used_when_no_explicit_one(monkeypatch):
    monkeypatch.setenv("EVAL_CALL_TIMEOUT", "0.05")
    release = threading.Event()
    with pytest.raises(ct.EvalCallTimeout):
        ct.call_with_timeout(lambda: release.wait(5))
    release.set()


def test_install_guards_provider_classes_and_is_idempotent(monkeypatch):
    import types
    fake = types.ModuleType("fake_llm_mod")
    release = threading.Event()

    class Slow:
        def chat(self, system, user):
            release.wait(5)
            return "late"

        def summarize(self, q, i, e):
            return "fast"

    fake.Slow = Slow
    monkeypatch.setitem(sys.modules, "fake_llm_mod", fake)
    monkeypatch.setattr(ct, "_TARGETS", (("fake_llm_mod", "Slow"), ("no_such_module_xyz", "Nope")))
    monkeypatch.setenv("EVAL_CALL_TIMEOUT", "0.05")
    assert sorted(ct.install()) == ["Slow.chat", "Slow.summarize"]
    assert ct.install() == []  # second call wraps nothing
    assert Slow().summarize(1, 2, 3) == "fast"
    with pytest.raises(ct.EvalCallTimeout):
        Slow().chat("s", "u")
    release.set()


def test_install_on_the_real_provider_classes_does_not_raise(monkeypatch):
    import anthropic_llm
    saved = []
    for module_name, class_name in ct._TARGETS:
        try:
            cls = getattr(__import__(module_name), class_name)
        except Exception:
            continue
        saved += [(cls, m, cls.__dict__[m]) for m in ct._METHODS if m in cls.__dict__]
    try:
        assert isinstance(ct.install(), list)
        assert getattr(anthropic_llm.AnthropicSummarizer.chat, "_eval_guarded", False)
    finally:
        for cls, m, fn in saved:  # leave the production classes unpatched for the rest of the suite
            setattr(cls, m, fn)


def test_every_llm_driver_installs_the_guard():
    drivers = [p for p in EVAL.glob("*.py") if p.name != "call_timeout.py"]
    missing = []
    for p in drivers:
        text = p.read_text()
        calls_llm = any(k in text for k in ("OrchestratorGraph", "PlannerGraph", "VerifierGraph", "AgentGraph", "default_llm"))
        if calls_llm and "call_timeout" not in text and p.name not in ("scoring.py", "e2e_cases.py", "generate_dataset.py", "generate_report.py", "generate_ecosystem_dataset.py"):
            missing.append(p.name)
    assert missing == []
