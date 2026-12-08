"""Opt-in LIVE real-plan Verifier measurement (billed). NOT run by default.
Two separately gated stages, each its own env var:

 1. PLAN  RUN_LIVE_PLANNER_TESTS=1 (+ provider gate): the real PlannerGraph
    (Haiku 5.5) plans the pool once into eval/verifier_realplan_planner_cache.json
    (resumable; cached queries are never re-planned; safety classifier off, as in
    the routing measurements). Then `python3 eval/build_verifier_realplan_set.py
    --build` freezes the set offline.
 2. JUDGE RUN_LIVE_VERIFIER_TESTS=1 (+ provider gate): VerifierGraph judges each
    real plan. Results -> eval/verifier_realplan_results_<model>.json.

    set -a && source .env && set +a        # never print .env
    unset LANGFUSE_PUBLIC_KEY LANGFUSE_SECRET_KEY LANGFUSE_HOST
    # 1. plan (cheap pool 250; use 392 for the full pool)
    RUN_LIVE_PLANNER_TESTS=1 RUN_LIVE_ANTHROPIC_TESTS=1 LLM_PROVIDER=anthropic LIVE_PLANNER_MODEL_ID=claude-haiku-5-5 \\
      LIVE_REALPLAN_POOL=250 LIVE_SPEND_CAP_USD=0.08 LIVE_PRICE_IN_PER_M=0.1 LIVE_PRICE_OUT_PER_M=0.5 \\
      python3 -m pytest tests/test_live_verifier_realplan.py -k plan_pool -s
    python3 eval/build_verifier_realplan_set.py --build
    # 2. judge (dev first; same model, then held-out only if the stop rule passes)
    RUN_LIVE_VERIFIER_TESTS=1 RUN_LIVE_ANTHROPIC_TESTS=1 LLM_PROVIDER=anthropic LIVE_VERIFIER_MODEL_ID=claude-haiku-5-5 \\
      LIVE_VERIFIER_SPLIT=dev LIVE_SPEND_CAP_USD=0.03 LIVE_PRICE_IN_PER_M=0.1 LIVE_PRICE_OUT_PER_M=0.5 \\
      python3 -m pytest tests/test_live_verifier_realplan.py -k judge -s

LIVE_VERIFIER_REPS overrides reps (default 2). The held-out split refuses to
run unless dev exists and its stop rule passed (LIVE_VERIFIER_SKIP_DEV=1
overrides) and refuses a second completed held-out run per model
(LIVE_VERIFIER_ALLOW_HELDOUT_RERUN=1 overrides; never use it to tune).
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

import build_verifier_realplan_set as bp  # noqa: E402
import run_verifier_eval as rv  # noqa: E402
import run_verifier_realplan as rr  # noqa: E402
from agent_common import default_llm  # noqa: E402
from planner_agent import PlannerGraph  # noqa: E402
from verifier_agent import VerifierGraph  # noqa: E402

_PROVIDER = os.environ.get("LLM_PROVIDER", "groq").lower()


def _provider_marks():
    return [
        pytest.mark.skipif(_PROVIDER == "openai" and os.environ.get("RUN_LIVE_OPENAI_TESTS") != "1", reason="set RUN_LIVE_OPENAI_TESTS=1"),
        pytest.mark.skipif(_PROVIDER == "bedrock" and os.environ.get("RUN_LIVE_BEDROCK_TESTS") != "1", reason="set RUN_LIVE_BEDROCK_TESTS=1"),
        pytest.mark.skipif(_PROVIDER == "anthropic" and os.environ.get("RUN_LIVE_ANTHROPIC_TESTS") != "1", reason="set RUN_LIVE_ANTHROPIC_TESTS=1"),
    ]


SPLIT = os.environ.get("LIVE_VERIFIER_SPLIT", "dev")
REPS = int(os.environ.get("LIVE_VERIFIER_REPS", "2"))
LIMIT = int(os.environ.get("LIVE_VERIFIER_LIMIT", "0"))
POOL = int(os.environ.get("LIVE_REALPLAN_POOL", str(bp.CHEAP_POOL)))
TAG = os.environ.get("LIVE_RUN_TAG", "r")
PACE = float(os.environ.get("LIVE_VERIFIER_PACE_SECONDS", "0.1"))
SPEND_CAP = float(os.environ.get("LIVE_SPEND_CAP_USD", "0") or 0)
PRICE_IN = float(os.environ.get("LIVE_PRICE_IN_PER_M", "0") or 0)
PRICE_OUT = float(os.environ.get("LIVE_PRICE_OUT_PER_M", "0") or 0)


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


class _UsageProxy:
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


def _llm(model_env):
    real = default_llm()
    if os.environ.get(model_env):
        real.model_id = os.environ[model_env]
    totals = {"prompt_tokens": 0, "completion_tokens": 0, "calls": 0}
    if _PROVIDER == "bedrock":
        _ = real.llm
        real._llm = _UsageProxy(real._llm, totals)
    else:
        totals = getattr(real, "usage_totals", None)
    return real, totals


@pytest.mark.skipif(os.environ.get("RUN_LIVE_PLANNER_TESTS") != "1", reason="live planning disabled; set RUN_LIVE_PLANNER_TESTS=1")
@pytest.mark.usefixtures("_real_sleep")
def test_live_plan_pool():
    for m in _provider_marks():
        if m.args and m.args[0]:
            pytest.skip(m.kwargs["reason"])
    os.environ["SAFETY_CLASSIFIER"] = "0"  # as in the routing measurements (llm is wrapped, so auto = off anyway)
    real, totals = _llm("LIVE_PLANNER_MODEL_ID")
    rec = rv.Recorder(real)
    planner = PlannerGraph(llm=rec)
    cache = bp.load_cache()
    pool = bp.select_pool(POOL)
    todo = [r for r in pool if r["query"] not in cache]
    print(f"[plan] pool={len(pool)} cached={len(pool) - len(todo)} to_plan={len(todo)} model={real.model_id}", flush=True)
    for n, rec_item in enumerate(todo, 1):
        if SPEND_CAP and _cost(totals) >= SPEND_CAP:
            print(f"[plan] spend cap {SPEND_CAP} reached at {n - 1}/{len(todo)}", flush=True)
            break
        _REAL_SLEEP(PACE)
        res = planner.handle(rec_item["query"])
        if rec.failed or getattr(res, "planner_failed", False):  # LLM outage: do not cache a keyword-fallback plan as if it were a Planner plan
            _REAL_SLEEP(10)
            continue
        cache[rec_item["query"]] = {"subtasks": res.subtasks, "used_fallback": bool(res.used_fallback),
                                     "planner_failed": bool(getattr(res, "planner_failed", False)), "model": real.model_id}
        if n % 25 == 0 or n == len(todo):
            bp.CACHE_PATH.write_text(json.dumps(cache, indent=1))
            print(f"[progress] {n}/{len(todo)} cost={_cost(totals):.4f}", flush=True)
    bp.CACHE_PATH.write_text(json.dumps(cache, indent=1))


@pytest.mark.skipif(os.environ.get("RUN_LIVE_VERIFIER_TESTS") != "1", reason="live verifier disabled; set RUN_LIVE_VERIFIER_TESTS=1")
def test_live_judge_realplans():
    for m in _provider_marks():
        if m.args and m.args[0]:
            pytest.skip(m.kwargs["reason"])
    assert SPLIT in ("dev", "heldout")
    data = rr.load_verified()
    items = [i for i in data["items"] if i["split"] == SPLIT]
    if LIMIT:
        items = items[:LIMIT]
    real, totals = _llm("LIVE_VERIFIER_MODEL_ID")
    safe = real.model_id.replace("/", "_").replace(":", "_")
    out = EVAL / f"verifier_realplan_results_{safe}.json"
    existing = json.loads(out.read_text()) if out.exists() else {}
    if SPLIT == "heldout" and not LIMIT:
        assert os.environ.get("LIVE_VERIFIER_ALLOW_HELDOUT_RERUN") == "1" or not rv.heldout_already_run(out), "held-out already run for this model"
        assert os.environ.get("LIVE_VERIFIER_SKIP_DEV") == "1" or rv.dev_exists(out), "run dev first"
        dev_stop = (existing.get("dev") or {}).get("summary", {}).get("stop_rule")
        assert os.environ.get("LIVE_VERIFIER_SKIP_DEV") == "1" or not dev_stop, f"dev stop rule tripped: {dev_stop}"
    rec = rv.Recorder(real)
    verifier = VerifierGraph(llm=rec)
    meta = {"provider": _PROVIDER, "split": SPLIT, "reps": REPS, "tag": TAG, "set_sha256": data["meta"]["sha256_of_items"]}

    def save(results, stopped):
        summary = rr.summarize_realplan(results, rec, totals, round(_cost(totals), 4), stopped, meta)
        summary["stop_rule"] = rr.stop_rule(summary)
        cur = json.loads(out.read_text()) if out.exists() else {}
        cur["heldout_partial" if (LIMIT and SPLIT == "heldout") else SPLIT] = {"summary": summary, "results": results}
        out.write_text(json.dumps(cur, indent=1))
        return summary

    results, stopped = rv.run_split(
        items, verifier, rec, reps=REPS, totals=totals, spend_fn=lambda: _cost(totals), spend_cap=SPEND_CAP,
        sleep=_REAL_SLEEP, pace=PACE,
        on_progress=lambda n, total, res: print(f"[progress] {n}/{total}", json.dumps(save(res, "in progress")["accuracy"]), flush=True),
    )
    print("[summary]", json.dumps(save(results, stopped)))
