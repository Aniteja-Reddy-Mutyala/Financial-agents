"""Direct Anthropic API wrapper, a fourth Summarizer provider next to
bedrock_llm.py, groq_llm.py and openai_llm.py — same interface
(`.model_id`, `.summarize(...)`, `.respond_ungrounded(...)`, `.chat(...)`,
raises a typed *Unavailable exception on any failure), selected with
LLM_PROVIDER=anthropic (see agent_common.default_llm).

This is the DIRECT Anthropic API (api.anthropic.com), not Claude on Amazon
Bedrock — it needs the `anthropic` package (`pip install anthropic` — not
in requirements.txt; opt-in like `groq`/`openai`) and ANTHROPIC_API_KEY
(see .env.example). Every call costs real money on the user's Anthropic
account, so calls are capped with max_tokens and the instance keeps
cumulative token totals (`.usage_totals`) so a run's cost can be computed.

Default model is claude-haiku-5-5 (the model every measurement in docs/ROUTING_MODEL_COMPARISON.md,
docs/VERIFIER_MODEL_COMPARISON.md and docs/REASONING_LEVELS_REPORT.md was run on); claude-sonnet-5-5 and
claude-opus-5-5 work by passing the id (verified live). NO temperature is ever sent: the anthropic SDK
(2.x) has no `temperature` parameter on messages.create, and the API itself
rejects it for claude-sonnet-5-5 and claude-opus-5-5 ("Extra inputs are not
permitted", HTTP 400) — so these models are not temperature-controllable and
the `temperature` constructor argument is accepted only for interface parity
with the other providers and ignored. Same empty-content /
stop_reason="max_tokens" guards as the other providers: a truncated answer
is raised as AnthropicUnavailable, never returned mid-sentence.

Prompt caching: the (stable) system prompt is sent as one content block
carrying `cache_control: {"type": "ephemeral", "ttl": "1h"}` — a 1-hour
cache instead of the API's 5-minute default — so repeated calls with the
same system prompt (every Planner/Verifier call) read it back at a fraction
of the input price instead of paying full price each time. ANTHROPIC_CACHE_TTL
= "1h" (default), "5m", or "off" (plain string system prompt, exactly the
pre-caching request). Per Anthropic's pricing docs a cache write costs 1.25x
(5m) or 2x (1h) the base input price and a cache read 0.1x (0.05x on some
5.x models; `cost_usd(read_multiplier=...)` takes the model's own figure); a prompt below
the model's minimum cacheable length is silently NOT cached (the call still
works, at normal price — check `usage_totals["cache_write_tokens"]`). If the
API ever rejects the cache_control/ttl parameter (HTTP 400) the call is
retried once without it and caching stays off for that instance
(`.cache_rejected`), never an exception. `cost_usd()` turns `.usage_totals`
into dollars with those multipliers.

Reasoning control (opt-in, default unchanged): claude-haiku-5-5 has NO
thinking-token budget (`budget_tokens` 400s); it runs adaptive thinking by
default at effort "medium" even when no parameter is sent.
ANTHROPIC_REASONING_EFFORT (or the `reasoning_effort` constructor arg):
unset/"default" = send nothing (the pre-existing request); "off" =
`thinking: {"type": "disabled"}`; "low"/"medium"/"high" =
`output_config: {"effort": ...}` with adaptive thinking. Thinking tokens are
billed as OUTPUT tokens and are already inside `usage.output_tokens`, so
`usage_totals["completion_tokens"]` and `cost_usd()` include them;
`usage_totals["thinking_blocks"]` counts responses carrying a thinking block
(text is omitted by default; `_text_of` only returns text blocks). With an
explicit effort max_tokens is raised to REASONING_MAX_TOKENS so thinking
cannot truncate the answer (a truncated answer still raises).
"""
import os
import sys

from llm_prompts import (
    SYSTEM_PROMPT,
    UNGROUNDED_SYSTEM_PROMPT,
    build_ungrounded_user_message,
    build_user_message,
)
from llm_timeouts import SDK_MAX_RETRIES, not_a_timeout, sdk_timeout
from retry_utils import log_retry, retry_with_backoff

DEFAULT_MODEL_ID = "claude-haiku-5-5"
MAX_TOKENS = 1200
# A caller that hands the model a long attached block (the email parse, #127/#128) may ask
# for a bigger cap per call via chat(max_tokens=...); thinking tokens count against it.
MAX_TOKENS_LONG_CONTEXT = 3000
CACHE_TTLS = ("1h", "5m")
DEFAULT_CACHE_TTL = "1h"
# Price multipliers on the base input price (Anthropic prompt-caching docs).
CACHE_WRITE_MULTIPLIER = {"5m": 1.25, "1h": 2.0}
CACHE_READ_MULTIPLIER = 0.1
REASONING_LEVELS = ("off", "low", "medium", "high")
REASONING_MAX_TOKENS = 4096


def reasoning_setting(explicit=None):
    """The reasoning level: the constructor value if given, else the
    ANTHROPIC_REASONING_EFFORT env var (read fresh on every call). Returns one
    of REASONING_LEVELS, or None (unset, "default" or unrecognised = send
    nothing, the pre-existing request)."""
    raw = explicit if explicit is not None else os.environ.get("ANTHROPIC_REASONING_EFFORT", "")
    raw = str(raw).strip().lower()
    return raw if raw in REASONING_LEVELS else None


def cache_ttl_setting():
    """The ANTHROPIC_CACHE_TTL env var, read fresh on every call: "1h"
    (default; also used for an unrecognised value), "5m", or None for
    "off" (no cache_control at all)."""
    raw = os.environ.get("ANTHROPIC_CACHE_TTL", DEFAULT_CACHE_TTL).strip().lower()
    if raw == "off":
        return None
    return raw if raw in CACHE_TTLS else DEFAULT_CACHE_TTL


def cost_usd(usage_totals, input_per_m, output_per_m, read_multiplier=CACHE_READ_MULTIPLIER):
    """Dollar cost of an AnthropicSummarizer's cumulative `usage_totals`,
    given the model's base per-million-token input and output prices, with
    cache writes billed at 1.25x (5m) / 2x (1h) and cache reads at
    `read_multiplier` (default 0.1x; some 5.x models are listed at 0.05x, so
    pass the model's own figure). `prompt_tokens` is the API's uncached
    input count."""
    t = usage_totals
    input_cost = (
        t.get("prompt_tokens", 0)
        + t.get("cache_write_5m_tokens", 0) * CACHE_WRITE_MULTIPLIER["5m"]
        + t.get("cache_write_1h_tokens", 0) * CACHE_WRITE_MULTIPLIER["1h"]
        + t.get("cache_read_tokens", 0) * read_multiplier
    ) * input_per_m
    return (input_cost + t.get("completion_tokens", 0) * output_per_m) / 1_000_000


class AnthropicUnavailable(Exception):
    pass


def _traced_generation(name, model, input_data):
    """Lazy import — agent_common imports this module at load time, so a
    top-level import would be circular (same as groq_llm.py)."""
    from agent_common import traced_generation

    return traced_generation(name, model, input_data)


def _text_of(response):
    """Concatenated text blocks of a Messages API response (thinking and
    tool blocks are ignored)."""
    parts = []
    for block in getattr(response, "content", None) or []:
        if getattr(block, "type", None) == "text":
            parts.append(getattr(block, "text", "") or "")
    return "".join(parts)


class AnthropicSummarizer:
    """Thin facade over the anthropic SDK's Messages endpoint."""

    def __init__(self, model_id=DEFAULT_MODEL_ID, api_key=None, temperature=0.2, reasoning_effort=None):
        self.model_id = model_id
        self.reasoning_effort = reasoning_effort  # None = use ANTHROPIC_REASONING_EFFORT
        self.api_key = api_key or os.environ.get("ANTHROPIC_API_KEY")
        self.temperature = temperature  # accepted for parity; never sent (see module docstring)
        self._client = None
        # prompt_tokens = the API's UNCACHED input tokens; cache traffic is
        # tracked separately (see cost_usd for how each is priced).
        self.usage_totals = {
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "calls": 0,
            "cache_write_5m_tokens": 0,
            "cache_write_1h_tokens": 0,
            "cache_read_tokens": 0,
            "thinking_blocks": 0,
        }
        self.cache_rejected = False

    @property
    def client(self):
        if self._client is None:
            try:
                import anthropic  # lazy import
            except ImportError as exc:
                raise AnthropicUnavailable(
                    "The `anthropic` package is not installed — pip install anthropic."
                ) from exc

            if not self.api_key:
                raise AnthropicUnavailable(
                    "No Anthropic API key found — set the ANTHROPIC_API_KEY environment variable."
                )
            self._client = anthropic.Anthropic(
                api_key=self.api_key, timeout=sdk_timeout(anthropic), max_retries=SDK_MAX_RETRIES
            )
        return self._client

    def _request_kwargs(self, system_prompt, user_message, cache_ttl=None, max_tokens=None):
        """cache_ttl: "1h"/"5m" sends the system prompt as one cached content
        block; None sends it as the plain string (the pre-caching request)."""
        system = system_prompt
        if cache_ttl:
            system = [
                {
                    "type": "text",
                    "text": system_prompt,
                    "cache_control": {"type": "ephemeral", "ttl": cache_ttl},
                }
            ]
        kwargs = {
            "model": self.model_id,
            "system": system,
            "messages": [{"role": "user", "content": user_message}],
            "max_tokens": max_tokens or MAX_TOKENS,
        }
        level = reasoning_setting(self.reasoning_effort)
        if level == "off":
            kwargs["thinking"] = {"type": "disabled"}
        elif level:
            kwargs["output_config"] = {"effort": level}
            kwargs["max_tokens"] = REASONING_MAX_TOKENS
        return kwargs

    def _create(self, client, system_prompt, user_message, ttl, max_tokens=None):
        """One messages.create. If caching was requested and the API
        rejects the cache_control/ttl parameter (HTTP 400), retry once
        without it and keep caching off for this instance."""
        if ttl and not self.cache_rejected:
            try:
                return client.messages.create(**self._request_kwargs(system_prompt, user_message, ttl, max_tokens))
            except Exception as exc:  # noqa: BLE001
                if getattr(exc, "status_code", None) != 400:
                    raise
                self.cache_rejected = True
                print(
                    f"[AnthropicSummarizer] {self.model_id} rejected cache_control (ttl={ttl}) "
                    f"with HTTP 400 — retrying without caching: {exc}",
                    file=sys.stderr,
                )
        return client.messages.create(**self._request_kwargs(system_prompt, user_message, None, max_tokens))

    def _record_usage(self, usage, ttl):
        t = self.usage_totals
        t["prompt_tokens"] += usage.input_tokens
        t["completion_tokens"] += usage.output_tokens
        t["cache_read_tokens"] += getattr(usage, "cache_read_input_tokens", 0) or 0
        breakdown = getattr(usage, "cache_creation", None)
        if breakdown is not None:
            t["cache_write_5m_tokens"] += getattr(breakdown, "ephemeral_5m_input_tokens", 0) or 0
            t["cache_write_1h_tokens"] += getattr(breakdown, "ephemeral_1h_input_tokens", 0) or 0
        else:
            written = getattr(usage, "cache_creation_input_tokens", 0) or 0
            t["cache_write_1h_tokens" if ttl == "1h" else "cache_write_5m_tokens"] += written

    def _complete(self, name, system_prompt, user_message, max_tokens=None):
        """The one place a message is created: traced, retried,
        usage-counted and guarded. Every public method delegates here."""
        client = self.client
        ttl = cache_ttl_setting()
        try:
            with _traced_generation(
                name=name,
                model=self.model_id,
                input_data={"system": system_prompt, "user": user_message},
            ) as generation:
                response = retry_with_backoff(
                    lambda: self._create(client, system_prompt, user_message, ttl, max_tokens),
                    retry_if=not_a_timeout,
                    on_retry=log_retry(f"AnthropicSummarizer.{name}"),
                )
                content = _text_of(response)
                if any(getattr(b, "type", None) in ("thinking", "redacted_thinking") for b in getattr(response, "content", None) or []):
                    self.usage_totals["thinking_blocks"] += 1
                usage = getattr(response, "usage", None)
                if usage is not None:
                    self._record_usage(usage, ttl)
                self.usage_totals["calls"] += 1
                if generation is not None:
                    if usage is None:
                        generation.update(output=content)
                    else:
                        details = {
                            "input": usage.input_tokens,
                            "output": usage.output_tokens,
                            "total": usage.input_tokens + usage.output_tokens,
                        }
                        for key in ("cache_creation_input_tokens", "cache_read_input_tokens"):
                            value = getattr(usage, key, 0) or 0
                            if value:
                                details[key] = value
                        generation.update(output=content, usage_details=details)
            if not content or not content.strip():
                raise AnthropicUnavailable(f"{self.model_id} returned empty content")
            if getattr(response, "stop_reason", None) == "max_tokens":
                raise AnthropicUnavailable(
                    f"{self.model_id} hit max_tokens before finishing the answer "
                    "(stop_reason='max_tokens') — treating as unavailable rather "
                    "than returning a truncated answer"
                )
            return content.strip()
        except AnthropicUnavailable:
            raise
        except Exception as exc:  # noqa: BLE001 - want to degrade gracefully either way
            raise AnthropicUnavailable(str(exc)) from exc

    def summarize(self, query, intent_description, evidence):
        """evidence: list of {source_id, title, text} dicts already filtered to citations."""
        user_message = build_user_message(query, intent_description, evidence)
        return self._complete("anthropic-summarize", SYSTEM_PROMPT, user_message)

    def respond_ungrounded(self, query):
        """Reply for a query retrieval did NOT ground; never handed any
        evidence, so it cannot cite a hallucinated regulation (see
        groq_llm.py / llm_prompts.py's UNGROUNDED_SYSTEM_PROMPT)."""
        user_message = build_ungrounded_user_message(query)
        return self._complete("anthropic-respond-ungrounded", UNGROUNDED_SYSTEM_PROMPT, user_message)

    def chat(self, system_prompt, user_message, max_tokens=None):
        """Generic call for callers outside the compliance prompt contract
        (Research, Planner, Verifier and the local-simulation agents).
        `max_tokens` raises the output cap for this one call (default MAX_TOKENS)."""
        return self._complete("anthropic-chat", system_prompt, user_message, max_tokens)


if __name__ == "__main__":
    llm = AnthropicSummarizer()
    print(llm.chat("You are terse.", "Say hello in three words."))
    print(llm.usage_totals)
