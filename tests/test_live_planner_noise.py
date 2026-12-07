"""Opt-in live measurement of PlannerGraph (safety classifier off) on the
frozen noise-variant set eval/routing_noise_variants.json (544 items, typos/
casing/voice/etc. over labelled queries; labels unchanged). 1 rep by default.
Fingerprint (meta.items_sha256) is verified before any call. Measures only.
Output: eval/routing_noise_results_<model>_<tag>.json

    set -a && source .env && set +a
    unset LANGFUSE_PUBLIC_KEY LANGFUSE_SECRET_KEY LANGFUSE_HOST
    RUN_LIVE_PLANNER_TESTS=1 RUN_LIVE_OPENAI_TESTS=1 LLM_PROVIDER=openai \\
      LIVE_PLANNER_MODEL_ID=gpt-4.1-mini python3 -m pytest tests/test_live_planner_noise.py -s

Env: LIVE_ROUTING_REPS (default 1), LIVE_ROUTING_LIMIT, LIVE_RUN_TAG,
LIVE_SPEND_CAP_USD + LIVE_PRICE_IN_PER_M / LIVE_PRICE_OUT_PER_M (Anthropic).
"""
import os
from pathlib import Path

import pytest

import live_planner_common as lpc

EVAL = Path(__file__).resolve().parent.parent / "eval"
SET_PATH = EVAL / "routing_noise_variants.json"
CARRY = ("id", "stratum", "style", "noise_kind", "source_id")

pytestmark = lpc.LIVE_MARKS


@pytest.fixture(autouse=True)
def _real_sleep(monkeypatch):
    monkeypatch.setattr("retry_utils.time.sleep", lpc.REAL_SLEEP)


def test_live_noise_routing_measure():
    items = lpc.load_verified(SET_PATH)
    reps = int(os.environ.get("LIVE_ROUTING_REPS", "1"))
    model = os.environ.get("LIVE_PLANNER_MODEL_ID") or os.environ.get("LLM_PROVIDER", "model")
    out = EVAL / f"routing_noise_results_{lpc.safe_model_name(model)}_{lpc.TAG}.json"
    lpc.run_live(items, out, reps, CARRY)
