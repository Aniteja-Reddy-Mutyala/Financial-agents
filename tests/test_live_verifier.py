"""Opt-in LIVE measurement of the top-level Verifier on the frozen
eval/verifier_eval_set.json (real, billed LLM calls). Own gate
RUN_LIVE_VERIFIER_TESTS=1 plus the per-provider gate. Measures only - no
accuracy assertion. Logic lives in eval/run_verifier_eval.py (tested offline
in tests/test_eval_verifier.py).

    set -a && source .env && set +a        # never print .env
    unset LANGFUSE_PUBLIC_KEY LANGFUSE_SECRET_KEY LANGFUSE_HOST
    RUN_LIVE_VERIFIER_TESTS=1 RUN_LIVE_ANTHROPIC_TESTS=1 LLM_PROVIDER=anthropic \\
      LIVE_VERIFIER_MODEL_ID=claude-haiku-5-5 LIVE_VERIFIER_SPLIT=dev \\
      LIVE_SPEND_CAP_USD=0.25 LIVE_PRICE_IN_PER_M=0.1 LIVE_PRICE_OUT_PER_M=0.5 \\
      python3 -m pytest tests/test_live_verifier.py -s

LIVE_VERIFIER_SPLIT=dev (default reps 2) | heldout (default reps 3);
LIVE_VERIFIER_REPS overrides; LIVE_VERIFIER_LIMIT=N first N items;
LIVE_RUN_TAG (default "r"); LIVE_SPEND_CAP_USD with LIVE_PRICE_IN_PER_M /
LIVE_PRICE_OUT_PER_M (all providers; Anthropic cache reads billed at 0.1x,
the conservative figure). Held-out guard: refuses unless a dev result exists
(LIVE_VERIFIER_SKIP_DEV=1 overrides) and refuses a second completed held-out
run for the same model (LIVE_VERIFIER_ALLOW_HELDOUT_RERUN=1 overrides).
Temperature: the providers' default (OpenAI/Bedrock 0.2; Anthropic cannot be
set, none is sent). Results: eval/verifier_results_<model>.json, with the
"dev" and "heldout" splits side by side.
"""
import json
import os
import sys
import time
from pathlib import Path

_REAL_SLEEP = time.sleep  # conftest's autouse fixture globally no-ops time.sleep

import pytest

EVAL = Path(__file__).resolve().parent.parent / "eval"
sys.path.insert(0, str(EVAL))

import run_verifier_eval as rv  # noqa: E402
from agent_common import default_llm  # noqa: E402
from verifier_agent import VerifierGraph  # noqa: E402

_PROVIDER = os.environ.get("LLM_PROVIDER", "groq").lower()

pytestmark = [
    pytest.mark.skipif(
        os.environ.get("RUN_LIVE_VERIFIER_TESTS") != "1",
        reason="live verifier measurement disabled by default (real LLM calls); set RUN_LIVE_VERIFIER_TESTS=1",
    ),
    pytest.mark.skipif(
        _PROVIDER == "openai" and os.environ.get("RUN_LIVE_OPENAI_TESTS") != "1",
        reason="LLM_PROVIDER=openai bills OpenAI; also set RUN_LIVE_OPENAI_TESTS=1",
    ),
    pytest.mark.skipif(
        _PROVIDER == "bedrock" and os.environ.get("RUN_LIVE_BEDROCK_TESTS") != "1",
        reason="LLM_PROVIDER=bedrock bills AWS; also set RUN_LIVE_BEDROCK_TESTS=1",
    ),
    pytest.mark.skipif(
        _PROVIDER == "anthropic" and os.environ.get("RUN_LIVE_ANTHROPIC_TESTS") != "1",
        reason="LLM_PROVIDER=anthropic bills Anthropic; also set RUN_LIVE_ANTHROPIC_TESTS=1",
    ),
]

SPLIT = os.environ.get("LIVE_VERIFIER_SPLIT", "dev")
REPS = int(os.environ.get("LIVE_VERIFIER_REPS", "2" if SPLIT == "dev" else "3"))
LIMIT = int(os.environ.get("LIVE_VERIFIER_LIMIT", "0"))
TAG = os.environ.get("LIVE_RUN_TAG", "r")
PACE = float(os.environ.get("LIVE_VERIFIER_PACE_SECONDS", "0.1"))
SPEND_CAP = float(os.environ.get("LIVE_SPEND_CAP_USD", "0") or 0)
PRICE_IN = float(os.environ.get("LIVE_PRICE_IN_PER_M", "0") or 0)
PRICE_OUT = float(os.environ.get("LIVE_PRICE_OUT_PER_M", "0") or 0)


class _UsageProxy:
    """Sums ChatBedrockConverse usage_metadata per .invoke()."""

    def __init__(self, inner, totals):
        self._inner, self._totals = inner, totals

    def invoke(self, *args, **kwargs):
        response = self._inner.invoke(*args, **kwargs)
        usage = getattr(response, "usage_metadata", None) or {}
        self._totals["prompt_tokens"] += usage.get("input_tokens", 0)
        self._totals["completion_tokens"] += usage.get("output_tokens", 0)
        self._totals["calls"] += 1
        return response

    def __getattr__(self, name):
        return getattr(self._inner, name)


@pytest.fixture(autouse=True)
def _real_sleep(monkeypatch):
    monkeypatch.setattr("retry_utils.time.sleep", _REAL_SLEEP)


def _cost(totals):
    if not totals:
        return 0.0
    if "cache_read_tokens" in totals:
        from anthropic_llm import cost_usd

        return cost_usd(totals, PRICE_IN, PRICE_OUT, read_multiplier=0.1)
    return (totals.get("prompt_tokens", 0) * PRICE_IN + totals.get("completion_tokens", 0) * PRICE_OUT) / 1e6


def test_live_verifier_measure():
    assert SPLIT in ("dev", "heldout"), "LIVE_VERIFIER_SPLIT must be dev or heldout"
    data = rv.load_verified()
    items = [i for i in data["items"] if i["split"] == SPLIT]
    if LIMIT:
        items = items[:LIMIT]
    real = default_llm()
    override = os.environ.get("LIVE_VERIFIER_MODEL_ID")
    if override:
        real.model_id = override
    safe = real.model_id.replace("/", "_").replace(":", "_")
    out = EVAL / f"verifier_results_{safe}.json"
    if SPLIT == "heldout":
        if not LIMIT:
            assert os.environ.get("LIVE_VERIFIER_ALLOW_HELDOUT_RERUN") == "1" or not rv.heldout_already_run(out), (
                "held-out already run for this model; it is touched once (override: LIVE_VERIFIER_ALLOW_HELDOUT_RERUN=1)"
            )
        assert os.environ.get("LIVE_VERIFIER_SKIP_DEV") == "1" or rv.dev_exists(out), (
            "run the dev split first (screen), or set LIVE_VERIFIER_SKIP_DEV=1"
        )
    totals = {"prompt_tokens": 0, "completion_tokens": 0, "calls": 0}
    if _PROVIDER == "bedrock":
        _ = real.llm
        real._llm = _UsageProxy(real._llm, totals)
    else:
        totals = getattr(real, "usage_totals", None)
    rec = rv.Recorder(real)
    verifier = VerifierGraph(llm=rec)
    meta = {"provider": _PROVIDER, "split": SPLIT, "reps": REPS, "tag": TAG, "set_sha256": data["meta"]["sha256_of_items"]}

    def save(results, stopped):
        summary = rv.summarize(results, rec, totals, round(_cost(totals), 4), stopped, meta)
        existing = json.loads(out.read_text()) if out.exists() else {}
        if LIMIT and SPLIT == "heldout":
            existing["heldout_partial"] = {"summary": summary, "results": results}  # never counts as the one held-out run
        else:
            existing[SPLIT] = {"summary": summary, "results": results}
        out.write_text(json.dumps(existing, indent=1))
        return summary

    results, stopped = rv.run_split(
        items, verifier, rec, reps=REPS, totals=totals, spend_fn=lambda: _cost(totals), spend_cap=SPEND_CAP,
        sleep=_REAL_SLEEP, pace=PACE,
        on_progress=lambda n, total, res: print(f"[progress] {n}/{total}", json.dumps(save(res, "in progress")["accuracy"]), flush=True),
    )
    print("[summary]", json.dumps(save(results, stopped)))
