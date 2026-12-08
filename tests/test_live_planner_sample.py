"""Opt-in live measurement on the frozen 120-query stratified sample of the
FRESH routing set (eval/routing_fresh_sample120.json, drawn from
eval/routing_fresh_set.json by eval/build_sample120.py): real LLM calls,
every query run REPS times through PlannerGraph (LLM + its deterministic
guards; the safety classifier stays off). A run is correct if the planned
agent SET equals any set in the item's `accepted`. Measures only - no
accuracy assertion. Per-run results (agent set, latency, token usage deltas)
go to eval/routing_sample120_results_<model>_<tag>.json. Both set files'
fingerprints must match before anything is called.

    set -a && source .env && set +a
    unset LANGFUSE_PUBLIC_KEY LANGFUSE_SECRET_KEY LANGFUSE_HOST
    RUN_LIVE_PLANNER_TESTS=1 RUN_LIVE_OPENAI_TESTS=1 LLM_PROVIDER=openai \\
      LIVE_PLANNER_MODEL_ID=gpt-5-nano python3 -m pytest tests/test_live_planner_sample.py -s

LIVE_ROUTING_REPS (default 3), LIVE_ROUTING_LIMIT=N (first N queries),
LIVE_RUN_TAG (output-file suffix, default "r"), LIVE_SPEND_CAP_USD with
LIVE_PRICE_IN_PER_M / LIVE_PRICE_OUT_PER_M (Anthropic only: stop cleanly once
the computed spend reaches the cap; cache reads billed at 0.1x, the
conservative figure).
"""
import hashlib
import json
import os
import time
from pathlib import Path

_REAL_SLEEP = time.sleep  # conftest's autouse fixture globally no-ops time.sleep

import pytest

from agent_common import default_llm
from planner_agent import PlannerGraph, default_planner_llm

_PROVIDER = os.environ.get("LLM_PROVIDER", "groq").lower()
EVAL = Path(__file__).resolve().parent.parent / "eval"
SET_PATH = EVAL / "routing_fresh_set.json"
SAMPLE_PATH = EVAL / "routing_fresh_sample120.json"

pytestmark = [
    pytest.mark.skipif(
        os.environ.get("RUN_LIVE_PLANNER_TESTS") != "1",
        reason="live planner routing test disabled by default (real LLM calls); set RUN_LIVE_PLANNER_TESTS=1",
    ),
    pytest.mark.skipif(
        _PROVIDER == "openai" and os.environ.get("RUN_LIVE_OPENAI_TESTS") != "1",
        reason="LLM_PROVIDER=openai bills OpenAI; also set RUN_LIVE_OPENAI_TESTS=1 to opt in",
    ),
    pytest.mark.skipif(
        _PROVIDER == "bedrock" and os.environ.get("RUN_LIVE_BEDROCK_TESTS") != "1",
        reason="LLM_PROVIDER=bedrock bills AWS; also set RUN_LIVE_BEDROCK_TESTS=1 to opt in",
    ),
    pytest.mark.skipif(
        _PROVIDER == "anthropic" and os.environ.get("RUN_LIVE_ANTHROPIC_TESTS") != "1",
        reason="LLM_PROVIDER=anthropic bills Anthropic; also set RUN_LIVE_ANTHROPIC_TESTS=1 to opt in",
    ),
]

REPS = int(os.environ.get("LIVE_ROUTING_REPS", "3"))
LIMIT = int(os.environ.get("LIVE_ROUTING_LIMIT", "0"))
TAG = os.environ.get("LIVE_RUN_TAG", "r")
PACE_SECONDS = float(os.environ.get("LIVE_PLANNER_PACE_SECONDS", "0.1"))
SPEND_CAP = float(os.environ.get("LIVE_SPEND_CAP_USD", "0") or 0)
PRICE_IN = float(os.environ.get("LIVE_PRICE_IN_PER_M", "0") or 0)
PRICE_OUT = float(os.environ.get("LIVE_PRICE_OUT_PER_M", "0") or 0)
INFRA_RETRIES = 3


class _UsageProxy:
    """Sums ChatBedrockConverse usage_metadata per .invoke()."""

    def __init__(self, inner, totals):
        self._inner = inner
        self._totals = totals

    def invoke(self, *args, **kwargs):
        response = self._inner.invoke(*args, **kwargs)
        usage = getattr(response, "usage_metadata", None) or {}
        self._totals["prompt_tokens"] += usage.get("input_tokens", 0)
        self._totals["completion_tokens"] += usage.get("output_tokens", 0)
        self._totals["calls"] += 1
        return response

    def __getattr__(self, name):
        return getattr(self._inner, name)


class _Recorder:
    def __init__(self, llm):
        self._llm = llm
        self.model_id = llm.model_id
        self.failed = False
        self.calls = 0
        self.seconds = 0.0

    def chat(self, *args, **kwargs):
        self.failed = False
        self.calls += 1
        start = time.perf_counter()
        try:
            return self._llm.chat(*args, **kwargs)
        except Exception:
            self.failed = True
            raise
        finally:
            self.seconds += time.perf_counter() - start


@pytest.fixture(autouse=True)
def _real_sleep(monkeypatch):
    monkeypatch.setattr("retry_utils.time.sleep", _REAL_SLEEP)


def _digest(items):
    return hashlib.sha256(json.dumps(items, sort_keys=True).encode()).hexdigest()


def _load_verified():
    data = json.loads(SET_PATH.read_text())
    digest = _digest(data["items"])
    expected = data["meta"]["sha256_of_items"]
    print(f"[set] sha256_of_items={digest} meta={expected} match={digest == expected}")
    assert digest == expected, "frozen set was modified - refusing to run"
    sample = json.loads(SAMPLE_PATH.read_text())
    assert sample["meta"]["source_sha256_of_items"] == expected, "sample was drawn from a different set"
    ids = set(sample["ids"])
    return [x for x in data["items"] if x["id"] in ids]


def _spend(totals):
    if not (SPEND_CAP and totals and "cache_read_tokens" in totals):
        return 0.0
    from anthropic_llm import cost_usd

    return cost_usd(totals, PRICE_IN, PRICE_OUT, read_multiplier=0.1)


def test_live_sample_routing_measure():
    items = _load_verified()
    if LIMIT:
        items = items[:LIMIT]
    override = os.environ.get("LIVE_PLANNER_MODEL_ID")
    if _PROVIDER == "anthropic":
        # Same construction as the product's Planner (per-agent reasoning
        # setting, PLANNER_REASONING_EFFORT), not the shared llm.
        os.environ["PLANNER_PROVIDER"] = "anthropic"
        if override:
            os.environ["PLANNER_MODEL_ID"] = override
        real = default_planner_llm(default_llm())
    else:
        real = default_llm()
        if override:
            real.model_id = override
    bedrock_totals = {"prompt_tokens": 0, "completion_tokens": 0, "calls": 0}
    if _PROVIDER == "bedrock":
        _ = real.llm  # build the lazy client, then wrap it to count tokens
        real._llm = _UsageProxy(real._llm, bedrock_totals)
    totals = bedrock_totals if _PROVIDER == "bedrock" else getattr(real, "usage_totals", None)
    rec = _Recorder(real)
    planner = PlannerGraph(llm=rec)
    safe = rec.model_id.replace("/", "_").replace(":", "_")
    out = EVAL / f"routing_sample120_results_{safe}_{TAG}.json"

    def snapshot(stopped=None):
        scored = [r for r in results if not r["infra_fail"]]
        return {
            "model": rec.model_id, "provider": _PROVIDER, "reps": REPS, "tag": TAG,
            "queries_done": len(results), "infra_failed_queries": len(results) - len(scored),
            "majority_correct": sum(r["majority_ok"] for r in scored),
            "runs_correct": sum(r["correct_runs"] for r in scored),
            "runs_total": sum(len(r["runs"]) for r in scored),
            "llm_calls": rec.calls, "avg_latency_s": round(rec.seconds / max(rec.calls, 1), 3),
            "usage_totals": dict(totals) if totals else None,
            "spend_usd_conservative": round(_spend(totals), 4) if SPEND_CAP else None,
            "stopped_early": stopped,
        }

    results = []
    stopped = None
    for n, q in enumerate(items, 1):
        if SPEND_CAP and _spend(totals) >= SPEND_CAP:
            stopped = f"spend cap {SPEND_CAP} reached before query {n}"
            break
        accepted = [set(s) for s in q["accepted"]]
        runs, infra_fail = [], False
        for _ in range(REPS):
            run = None
            for attempt in range(INFRA_RETRIES):
                _REAL_SLEEP(PACE_SECONDS)
                before = dict(totals) if totals else {}
                t0 = time.perf_counter()
                got = {t["agent"] for t in planner.handle(q["query"]).subtasks}
                wall = time.perf_counter() - t0
                if not rec.failed:
                    run = {
                        "agents": sorted(got), "latency_s": round(wall, 3),
                        "usage": {k: v - before.get(k, 0) for k, v in (totals or {}).items()},
                    }
                    break
                _REAL_SLEEP(15 * (attempt + 1))
            if run is None:
                infra_fail = True
                break
            runs.append(run)
        correct = sum(set(r["agents"]) in accepted for r in runs)
        results.append({
            "id": q["id"], "stratum": q["stratum"], "style": q["style"],
            "query": q["query"], "accepted": q["accepted"], "expected": q["expected"],
            "runs": runs, "correct_runs": correct,
            "majority_ok": bool(runs) and correct * 2 > len(runs), "infra_fail": infra_fail,
        })
        if n % 20 == 0 or n == len(items):
            print(f"[progress] {n}/{len(items)} {json.dumps(snapshot())}", flush=True)
            out.write_text(json.dumps({"summary": snapshot(), "results": results}, indent=1))

    summary = snapshot(stopped)
    print("[summary]", json.dumps(summary))
    out.write_text(json.dumps({"summary": summary, "results": results}, indent=1))
