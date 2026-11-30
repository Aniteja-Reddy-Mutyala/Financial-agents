"""Tests for retry_with_backoff/log_retry (retry_utils.py) — the shared
bounded-retry helper used by every live external call (bedrock_llm.py,
groq_llm.py, bedrock_embeddings.py, web_search.py). conftest.py's
autouse fixture fakes retry_utils.time.sleep globally so these (and every
other test exercising a retry path) run with no real delay; sleep CALLS
themselves are still real here so we can assert the backoff/jitter math
and the attempt count precisely.
"""
import pytest

from retry_utils import DEFAULT_MAX_RETRIES, log_retry, retry_with_backoff


def test_clear_cut_succeeds_on_first_attempt_without_retrying():
    calls = []

    def fn():
        calls.append(1)
        return "ok"

    assert retry_with_backoff(fn) == "ok"
    assert len(calls) == 1


def test_clear_cut_retries_then_succeeds():
    calls = {"n": 0}

    def fn():
        calls["n"] += 1
        if calls["n"] < 3:
            raise RuntimeError(f"transient failure #{calls['n']}")
        return "ok"

    assert retry_with_backoff(fn, max_retries=3) == "ok"
    assert calls["n"] == 3  # failed twice, succeeded on the 3rd attempt


def test_edge_exhausts_retries_then_raises_the_last_exception():
    calls = {"n": 0}

    def fn():
        calls["n"] += 1
        raise RuntimeError(f"attempt {calls['n']}")

    with pytest.raises(RuntimeError, match="attempt 4"):
        retry_with_backoff(fn, max_retries=3)
    # This IS the terminating condition: exactly max_retries + 1 attempts
    # total, never retried again after the last one fails.
    assert calls["n"] == 4


def test_edge_max_retries_zero_means_exactly_one_attempt():
    calls = {"n": 0}

    def fn():
        calls["n"] += 1
        raise RuntimeError("fails")

    with pytest.raises(RuntimeError):
        retry_with_backoff(fn, max_retries=0)
    assert calls["n"] == 1


def test_edge_backoff_delay_grows_and_is_capped_at_max_delay():
    delays = []

    def fn():
        if len(delays) < 4:
            raise RuntimeError("keep failing")
        return "ok"

    def on_retry(attempt, exc, delay):
        delays.append(delay)

    retry_with_backoff(fn, max_retries=5, base_delay=1.0, max_delay=3.0, on_retry=on_retry)
    assert delays == [1.0, 2.0, 3.0, 3.0]  # doubles each time, capped at max_delay


def test_edge_only_retries_matching_exception_types():
    def fn():
        raise ValueError("not a retryable type here")

    with pytest.raises(ValueError):
        retry_with_backoff(fn, max_retries=3, retryable_exceptions=(RuntimeError,))


def test_default_max_retries_is_three():
    # Regression guard: the recommended policy this project settled on
    # (3 retries, exponential backoff capped at 10s) — see CLAUDE.md /
    # bedrock-llm-integration for why this is bounded, not unbounded.
    assert DEFAULT_MAX_RETRIES == 3


def test_log_retry_prints_a_non_silent_notice(capsys):
    callback = log_retry("SomeProvider.some_call")
    callback(1, RuntimeError("boom"), 2.0)
    captured = capsys.readouterr()
    assert "SomeProvider.some_call" in captured.err
    assert "attempt 1" in captured.err
    assert "boom" in captured.err
