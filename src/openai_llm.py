"""OpenAI wrapper, a third Summarizer provider next to bedrock_llm.py's
BedrockSummarizer and groq_llm.py's GroqSummarizer — same interface
(`.model_id`, `.summarize(...)`, `.respond_ungrounded(...)`, `.chat(...)`,
raises a typed *Unavailable exception on any failure), selected with
LLM_PROVIDER=openai (see agent_common.default_llm).

Needs the `openai` package (`pip install openai` — not in
requirements.txt; opt-in like `groq`) and OPENAI_API_KEY (see
.env.example). Every call costs real money on the user's OpenAI account,
so calls are capped with max_completion_tokens and the instance keeps
cumulative token totals (`.usage_totals`) so a run's cost can be computed.

Default model is gpt-4.1-mini: non-reasoning, so latency/token spend is
steady and temperature is honoured. Reasoning models (id starting gpt-5,
o1, o3, o4) reject a custom temperature and spend hidden tokens thinking,
so for those temperature is omitted and `reasoning_effort` is sent from
the OPENAI_REASONING_EFFORT env var (default "minimal"). Same empty-
content / finish_reason="length" guards as groq_llm.py: a truncated
answer is raised as OpenAIUnavailable, never returned mid-sentence.
"""
import os

from llm_prompts import (
    SYSTEM_PROMPT,
    UNGROUNDED_SYSTEM_PROMPT,
    build_ungrounded_user_message,
    build_user_message,
)
from llm_timeouts import SDK_MAX_RETRIES, not_a_timeout, sdk_timeout
from retry_utils import log_retry, retry_with_backoff

DEFAULT_MODEL_ID = "gpt-4.1-mini"
MAX_COMPLETION_TOKENS = 1200
_REASONING_PREFIXES = ("gpt-5", "o1", "o3", "o4")


class OpenAIUnavailable(Exception):
    pass


def is_reasoning_model(model_id):
    return model_id.lower().startswith(_REASONING_PREFIXES)


def _traced_generation(name, model, input_data):
    """Lazy import — agent_common imports this module at load time, so a
    top-level import would be circular (same as groq_llm.py)."""
    from agent_common import traced_generation

    return traced_generation(name, model, input_data)


class OpenAISummarizer:
    """Thin facade over the openai SDK's chat completions endpoint."""

    def __init__(self, model_id=DEFAULT_MODEL_ID, api_key=None, temperature=0.2):
        self.model_id = model_id
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY")
        self.temperature = temperature
        self._client = None
        self.usage_totals = {"prompt_tokens": 0, "completion_tokens": 0, "calls": 0}

    @property
    def client(self):
        if self._client is None:
            import openai  # lazy import
            from openai import OpenAI

            if not self.api_key:
                raise OpenAIUnavailable(
                    "No OpenAI API key found — set the OPENAI_API_KEY environment variable."
                )
            self._client = OpenAI(
                api_key=self.api_key, timeout=sdk_timeout(openai), max_retries=SDK_MAX_RETRIES
            )
        return self._client

    def _request_kwargs(self, system_prompt, user_message):
        kwargs = {
            "model": self.model_id,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_message},
            ],
            "max_completion_tokens": MAX_COMPLETION_TOKENS,
        }
        if is_reasoning_model(self.model_id):
            kwargs["reasoning_effort"] = os.environ.get("OPENAI_REASONING_EFFORT", "minimal")
        else:
            kwargs["temperature"] = self.temperature
        return kwargs

    def _complete(self, name, system_prompt, user_message):
        """The one place a chat completion is made: traced, retried,
        usage-counted and guarded. Every public method delegates here."""
        client = self.client
        kwargs = self._request_kwargs(system_prompt, user_message)
        try:
            with _traced_generation(
                name=name,
                model=self.model_id,
                input_data={"system": system_prompt, "user": user_message},
            ) as generation:
                response = retry_with_backoff(
                    lambda: client.chat.completions.create(**kwargs),
                    retry_if=not_a_timeout,
                    on_retry=log_retry(f"OpenAISummarizer.{name}"),
                )
                choice = response.choices[0]
                content = choice.message.content
                usage = getattr(response, "usage", None)
                if usage is not None:
                    self.usage_totals["prompt_tokens"] += usage.prompt_tokens
                    self.usage_totals["completion_tokens"] += usage.completion_tokens
                self.usage_totals["calls"] += 1
                if generation is not None:
                    if usage is None:
                        generation.update(output=content)
                    else:
                        generation.update(
                            output=content,
                            usage_details={
                                "input": usage.prompt_tokens,
                                "output": usage.completion_tokens,
                                "total": usage.total_tokens,
                            },
                        )
            if not content or not content.strip():
                raise OpenAIUnavailable(
                    f"{self.model_id} returned empty content (a reasoning model "
                    "can spend its whole budget thinking before any visible output)"
                )
            if choice.finish_reason == "length":
                raise OpenAIUnavailable(
                    f"{self.model_id} hit max_completion_tokens before finishing the "
                    "answer (finish_reason='length') — treating as unavailable "
                    "rather than returning a truncated answer"
                )
            return content.strip()
        except OpenAIUnavailable:
            raise
        except Exception as exc:  # noqa: BLE001 - want to degrade gracefully either way
            raise OpenAIUnavailable(str(exc)) from exc

    def summarize(self, query, intent_description, evidence):
        """evidence: list of {source_id, title, text} dicts already filtered to citations."""
        user_message = build_user_message(query, intent_description, evidence)
        return self._complete("openai-summarize", SYSTEM_PROMPT, user_message)

    def respond_ungrounded(self, query):
        """Reply for a query retrieval did NOT ground; never handed any
        evidence, so it cannot cite a hallucinated regulation (see
        groq_llm.py / llm_prompts.py's UNGROUNDED_SYSTEM_PROMPT)."""
        user_message = build_ungrounded_user_message(query)
        return self._complete("openai-respond-ungrounded", UNGROUNDED_SYSTEM_PROMPT, user_message)

    def chat(self, system_prompt, user_message):
        """Generic call for callers outside the compliance prompt contract
        (Research, Planner, Verifier and the local-simulation agents)."""
        return self._complete("openai-chat", system_prompt, user_message)


if __name__ == "__main__":
    llm = OpenAISummarizer()
    print(llm.chat("You are terse.", "Say hello in three words."))
    print(llm.usage_totals)
