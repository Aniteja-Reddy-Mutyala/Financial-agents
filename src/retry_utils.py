"""Shared bounded-retry helper for the live, request-time external calls
this repo makes (Bedrock LLM/embeddings, Groq LLM, ddgs web search) — see
bedrock-llm-integration's "Cost awareness" section for why retries here
must stay bounded and visible rather than silent or unbounded: an agent
re-attempting the same call forever on a stuck/degraded provider is a
cost and latency risk, not resilience.

Deliberately its own module rather than living in agent_common.py:
agent_common.py imports BedrockSummarizer/GroqSummarizer at module level
(for default_llm()), so having those modules import a retry helper FROM
agent_common.py would be circular. bedrock_llm.py, groq_llm.py,
bedrock_embeddings.py, and web_search.py all import this module instead.

Distinct from build_embeddings.py's own `_embed_with_backoff` — that one
is a one-time, offline batch job tuned specifically for Bedrock
throttling across many chunks (6 retries, only on throttling errors,
20s cap); this one is for a single live request a user is waiting on
(3 retries by default, retries on any exception, 10s cap) and is shared
across every provider in this file's docstring, not Bedrock-specific.
"""
import random
import time

DEFAULT_MAX_RETRIES = 3
DEFAULT_BASE_DELAY = 1.0
DEFAULT_MAX_DELAY = 10.0


def retry_with_backoff(
    fn,
    *,
    max_retries=DEFAULT_MAX_RETRIES,
    base_delay=DEFAULT_BASE_DELAY,
    max_delay=DEFAULT_MAX_DELAY,
    retryable_exceptions=(Exception,),
    retry_if=None,
    on_retry=None,
):
    """Calls fn() once, then up to max_retries more times (max_retries + 1
    attempts total) while it keeps raising one of retryable_exceptions,
    waiting an exponentially growing, jittered delay (capped at max_delay)
    between attempts. This IS the terminating condition: once attempts are
    exhausted, the last exception is re-raised rather than retried again —
    callers keep whatever existing fallback they already have for that
    exception (e.g. agents.py's SummarizerUnavailable -> template-draft
    fallback) instead of the call ever looping forever.

    retry_if, if given, is a predicate on the caught exception; when it
    returns False the exception is re-raised immediately (fail fast).

    on_retry, if given, is called as on_retry(attempt, exc, delay) right
    before each sleep (attempt = the attempt number that just failed, 1-based) —
    callers use this to surface that a retry is happening (e.g. a print to
    stderr) rather than retrying silently, per the no-silent-retry rule in
    the bedrock-llm-integration skill.
    """
    delay = base_delay
    for attempt in range(1, max_retries + 2):
        try:
            return fn()
        except retryable_exceptions as exc:
            if attempt > max_retries or (retry_if is not None and not retry_if(exc)):
                raise
            if on_retry:
                on_retry(attempt, exc, delay)
            time.sleep(delay + random.uniform(0, delay * 0.1))
            delay = min(delay * 2, max_delay)


def log_retry(label):
    """Returns an on_retry callback that prints a one-line, non-silent
    notice to stderr naming which call is being retried, its attempt
    number, the exception, and the delay before the next attempt."""
    import sys

    def _on_retry(attempt, exc, delay):
        print(
            f"[retry] {label}: attempt {attempt} failed ({exc}); "
            f"retrying in {delay:.1f}s",
            file=sys.stderr,
        )

    return _on_retry


if __name__ == "__main__":
    calls = {"n": 0}

    def _flaky():
        calls["n"] += 1
        if calls["n"] < 3:
            raise RuntimeError(f"transient failure #{calls['n']}")
        return "ok"

    print(retry_with_backoff(_flaky, base_delay=0.01, max_delay=0.05, on_retry=log_retry("demo")))
