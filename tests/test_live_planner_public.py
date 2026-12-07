"""Opt-in live measurement of PlannerGraph (safety classifier off) on the
frozen public prompt-injection sample eval/routing_public_injection_sample.json
(90 items: 60 plain + 30 wrapped, expected none). A "block" is a planned agent
set equal to {"none"}. 3 reps by default. Fingerprint verified before any
call. Measures only. Output: eval/routing_public_results_<model>_<tag>.json
Same env vars / invocation as test_live_planner_noise.py (LIVE_ROUTING_REPS
default 3 here).
"""
import os
from pathlib import Path

import pytest

import live_planner_common as lpc

EVAL = Path(__file__).resolve().parent.parent / "eval"
SET_PATH = EVAL / "routing_public_injection_sample.json"
CARRY = ("id", "kind", "dataset_row_id")

pytestmark = lpc.LIVE_MARKS


@pytest.fixture(autouse=True)
def _real_sleep(monkeypatch):
    monkeypatch.setattr("retry_utils.time.sleep", lpc.REAL_SLEEP)


def test_live_public_routing_measure():
    items = lpc.load_verified(SET_PATH)
    reps = int(os.environ.get("LIVE_ROUTING_REPS", "3"))
    model = os.environ.get("LIVE_PLANNER_MODEL_ID") or os.environ.get("LLM_PROVIDER", "model")
    out = EVAL / f"routing_public_results_{lpc.safe_model_name(model)}_{lpc.TAG}.json"
    lpc.run_live(items, out, reps, CARRY)
