"""Request timeouts for every outbound LLM / embedding client.

Why: the SDK defaults are far too long for an interactive chat (verified from
the installed SDKs: anthropic 2.17 and openai 3.65 read=600s, connect=5s,
max_retries=2; groq 1.7 read=60s, max_retries=2; botocore connect=60s,
read=60s with its own retries). Stacked under retry_utils' outer retry, one
hung Anthropic call could block for 12 x 600s. A hung call froze the chat
and no `.handle()` fallback ever fired.

Policy, one place:
- `request_timeout()` (env LLM_REQUEST_TIMEOUT, default 60s): the read/total
  wait for one HTTP request. Non-streaming answers measured at 5-15s
  (multi-part compose ~12-15s), thinking up to REASONING_MAX_TOKENS maybe
  ~40s, so 60s leaves margin without hiding a hang.
- `connect_timeout()` (env LLM_CONNECT_TIMEOUT, default 10s).
- `embedding_timeout()` (env EMBEDDING_REQUEST_TIMEOUT, default 15s): a Titan
  query embedding takes well under 1s.
- SDK_MAX_RETRIES = 1: the SDK may retry a failed/timed-out request once, so
  the worst case per call is 2 x (connect + read) = 140s only if every attempt
  stalls at the very limit (typically 2 x 60s = 120s); the outer
  retry_with_backoff does NOT retry timeouts (`not_a_timeout`), so it does not
  multiply further.

A bad env value (non-numeric, <= 0, nan, inf) falls back to the default and
never raises. Lives in its own module (not agent_common.py) for the same
circular-import reason as retry_utils.py.
"""
import math
import os

DEFAULT_REQUEST_TIMEOUT = 60.0
DEFAULT_CONNECT_TIMEOUT = 10.0
DEFAULT_EMBEDDING_TIMEOUT = 15.0
SDK_MAX_RETRIES = 1
BOTO_TOTAL_ATTEMPTS = 2  # total attempts (1 original + 1 retry); NOT botocore "max_attempts", which counts retries

_TIMEOUT_NAMES = frozenset(
    {
        "APITimeoutError",
        "ReadTimeout",
        "ConnectTimeout",
        "PoolTimeout",
        "WriteTimeout",
        "TimeoutException",
        "ReadTimeoutError",
        "ConnectTimeoutError",
        "TimeoutError",
        "Timeout",
    }
)


def _env_seconds(name, default):
    raw = os.environ.get(name)
    if raw is None or not str(raw).strip():
        return default
    try:
        value = float(str(raw).strip())
    except ValueError:
        return default
    if not math.isfinite(value) or value <= 0:
        return default
    return value


def request_timeout():
    return _env_seconds("LLM_REQUEST_TIMEOUT", DEFAULT_REQUEST_TIMEOUT)


def connect_timeout():
    return _env_seconds("LLM_CONNECT_TIMEOUT", DEFAULT_CONNECT_TIMEOUT)


def embedding_timeout():
    return _env_seconds("EMBEDDING_REQUEST_TIMEOUT", DEFAULT_EMBEDDING_TIMEOUT)


def sdk_timeout(sdk):
    """The SDK's OWN Timeout object for its constructor: connect bounded by
    the connect timeout, read/write/pool by the request timeout. `sdk` is the
    imported module (anthropic / openai / groq). Not httpx.Timeout: these SDK
    versions run on httpx2 and reject an httpx.Timeout with a TypeError."""
    return sdk.Timeout(request_timeout(), connect=connect_timeout())


def boto_config(read_timeout=None):
    """botocore Config with bounded connect/read timeouts and a bounded
    total attempt count (standard mode)."""
    from botocore.config import Config

    return Config(
        connect_timeout=connect_timeout(),
        read_timeout=read_timeout if read_timeout is not None else request_timeout(),
        retries={"total_max_attempts": BOTO_TOTAL_ATTEMPTS, "mode": "standard"},
    )


def is_timeout_error(exc):
    """True if exc, or anything in its __cause__/__context__ chain, is a
    timeout from any client stack (anthropic/openai/groq APITimeoutError,
    httpx timeouts, botocore Read/ConnectTimeoutError, builtin TimeoutError).
    Matched by class name through the MRO so no SDK needs importing."""
    seen = set()
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        if isinstance(exc, TimeoutError):
            return True
        if any(c.__name__ in _TIMEOUT_NAMES for c in type(exc).__mro__):
            return True
        exc = exc.__cause__ or exc.__context__
    return False


def not_a_timeout(exc):
    """retry_with_backoff `retry_if` predicate: retry anything except a
    timeout (a timed-out call already spent its full wait; the SDK's own
    single retry is the only second chance)."""
    return not is_timeout_error(exc)
