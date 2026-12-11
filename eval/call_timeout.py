"""Per-call wall-clock timeout for the eval drivers (eval/*.py).

An earlier eval hung ~58 minutes on ONE API call: none of the provider clients set a request timeout of their own, so
a stalled connection blocks forever (or, for the Anthropic SDK, up to its default 10-minute timeout times its retries).
`install()` wraps the LLM methods of the four provider classes (summarize / chat / respond_ungrounded) so that a call
that takes longer than EVAL_CALL_TIMEOUT seconds (default 90) is abandoned, logged, and retried ONCE; a second timeout
raises EvalCallTimeout. The agents already catch an LLM exception and degrade to their static/template answer, so a hung
call becomes an ordinary static-fallback rep (the drivers treat those as invalid/discarded, not as failures) and the
run goes on. This only touches the eval process: nothing in src/ imports this module and production clients are unchanged.

    import call_timeout; call_timeout.install()      # one line near the top of a driver; idempotent

EVAL_CALL_TIMEOUT=0 turns the guard off. The stuck call keeps running in a daemon thread until the OS gives up on it.
"""
import functools
import os
import sys
import threading
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE.parent / "src"
for _p in (str(SRC), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

DEFAULT_TIMEOUT = 90.0
STATS = {"timeouts": 0, "retried_ok": 0, "gave_up": 0}  # read by a driver that wants to report them
_INSTALLED = set()


class EvalCallTimeout(Exception):
    """One guarded call exceeded the wall-clock limit twice (first try and the single retry)."""


def timeout_seconds() -> float:
    """EVAL_CALL_TIMEOUT seconds (float); bad/negative values fall back to the default; 0 disables."""
    raw = os.environ.get("EVAL_CALL_TIMEOUT")
    if raw is None or not str(raw).strip():
        return DEFAULT_TIMEOUT
    try:
        value = float(raw)
    except ValueError:
        return DEFAULT_TIMEOUT
    return value if value >= 0 else DEFAULT_TIMEOUT


def _log(msg: str) -> None:
    print(f"[eval-call-timeout] {msg}", file=sys.stderr, flush=True)


def _run_once(fn, args, kwargs, limit):
    box = {}

    def target():
        try:
            box["value"] = fn(*args, **kwargs)
        except BaseException as exc:  # noqa: BLE001 - handed back to the caller's thread
            box["error"] = exc

    worker = threading.Thread(target=target, daemon=True)
    worker.start()
    worker.join(limit)
    if worker.is_alive():
        return False, None, None
    return True, box.get("value"), box.get("error")


def call_with_timeout(fn, *args, timeout=None, label="call", retries=1, **kwargs):
    """fn(*args, **kwargs) with a wall-clock limit. A timeout is logged and the call retried up to `retries` (default 1)
    times; if every try times out EvalCallTimeout is raised. fn's own exceptions pass through unchanged (no retry)."""
    limit = timeout_seconds() if timeout is None else timeout
    if not limit:
        return fn(*args, **kwargs)
    for attempt in range(retries + 1):
        finished, value, error = _run_once(fn, args, kwargs, limit)
        if finished:
            if attempt:
                STATS["retried_ok"] += 1
            if error is not None:
                raise error
            return value
        STATS["timeouts"] += 1
        _log(f"{label} exceeded {limit:g}s (try {attempt + 1} of {retries + 1})" + ("; retrying once" if attempt < retries else "; giving up"))
    STATS["gave_up"] += 1
    raise EvalCallTimeout(f"{label} exceeded {limit:g}s on {retries + 1} tries")


def guard(fn, label=None):
    """A drop-in replacement for `fn` (a method) that runs through call_with_timeout."""
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        return call_with_timeout(fn, *args, label=label or getattr(fn, "__qualname__", "call"), **kwargs)
    wrapper._eval_guarded = True
    return wrapper


_TARGETS = (
    ("bedrock_llm", "BedrockSummarizer"), ("groq_llm", "GroqSummarizer"),
    ("anthropic_llm", "AnthropicSummarizer"), ("openai_llm", "OpenAISummarizer"),
    ("llm_judge", "GroqJudge"), ("llm_judge", "BedrockJudge"),  # eval/llm_judge.py (the LLM-judge pass)
)
_METHODS = ("summarize", "chat", "respond_ungrounded", "complete")


def install() -> list:
    """Guard the LLM methods of every provider class that can be imported. Idempotent; returns 'Class.method' names
    newly wrapped. A provider module that cannot be imported is skipped."""
    done = []
    for module_name, class_name in _TARGETS:
        try:
            cls = getattr(__import__(module_name), class_name)
        except Exception:  # noqa: BLE001 - optional provider not installed
            continue
        for method in _METHODS:
            fn = cls.__dict__.get(method)
            if fn is None or getattr(fn, "_eval_guarded", False):
                continue
            setattr(cls, method, guard(fn, f"{class_name}.{method}"))
            done.append(f"{class_name}.{method}")
    return done
