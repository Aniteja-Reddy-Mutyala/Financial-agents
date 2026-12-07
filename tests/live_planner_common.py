"""Shared machinery for the opt-in live planner measurement runners
(test_live_planner_noise.py, test_live_planner_public.py). Not a test module.
Real LLM calls through PlannerGraph (safety classifier off); a run is correct
if the planned agent SET equals any set in the item's `accepted`. See
tests/test_live_planner_sample.py for the env-var / spend-cap conventions.
"""
import hashlib
import json
import os
import time

REAL_SLEEP = time.sleep  # conftest's autouse fixture globally no-ops time.sleep

import pytest

PROVIDER = os.environ.get("LLM_PROVIDER", "groq").lower()
TAG = os.environ.get("LIVE_RUN_TAG", "r")
LIMIT = int(os.environ.get("LIVE_ROUTING_LIMIT", "0"))
PACE_SECONDS = float(os.environ.get("LIVE_PLANNER_PACE_SECONDS", "0.1"))
SPEND_CAP = float(os.environ.get("LIVE_SPEND_CAP_USD", "0") or 0)
PRICE_IN = float(os.environ.get("LIVE_PRICE_IN_PER_M", "0") or 0)
PRICE_OUT = float(os.environ.get("LIVE_PRICE_OUT_PER_M", "0") or 0)
INFRA_RETRIES = 3

LIVE_MARKS = [
    pytest.mark.skipif(
        os.environ.get("RUN_LIVE_PLANNER_TESTS") != "1",
        reason="live planner routing test disabled by default (real LLM calls); set RUN_LIVE_PLANNER_TESTS=1",
    ),
    pytest.mark.skipif(
        PROVIDER == "openai" and os.environ.get("RUN_LIVE_OPENAI_TESTS") != "1",
        reason="LLM_PROVIDER=openai bills OpenAI; also set RUN_LIVE_OPENAI_TESTS=1 to opt in",
    ),
    pytest.mark.skipif(
        PROVIDER == "bedrock" and os.environ.get("RUN_LIVE_BEDROCK_TESTS") != "1",
        reason="LLM_PROVIDER=bedrock bills AWS; also set RUN_LIVE_BEDROCK_TESTS=1 to opt in",
    ),
    pytest.mark.skipif(
        PROVIDER == "anthropic" and os.environ.get("RUN_LIVE_ANTHROPIC_TESTS") != "1",
        reason="LLM_PROVIDER=anthropic bills Anthropic; also set RUN_LIVE_ANTHROPIC_TESTS=1 to opt in",
    ),
]


class UsageProxy:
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


class Recorder:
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


def items_digest(items):
    """Same canonical form both build scripts hash with."""
    return hashlib.sha256(json.dumps(items, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def load_verified(path):
    data = json.loads(path.read_text())
    digest = items_digest(data["items"])
    expected = data["meta"]["items_sha256"]
    print(f"[set] {path.name} items_sha256={digest} meta={expected} match={digest == expected}")
    assert digest == expected, "frozen set was modified - refusing to run"
    return data["items"]


def spend(totals):
    if not (SPEND_CAP and totals and "cache_read_tokens" in totals):
        return 0.0
    from anthropic_llm import cost_usd

    return cost_usd(totals, PRICE_IN, PRICE_OUT, read_multiplier=0.1)


def run_live(items, out_path, reps, carry_keys):
    from agent_common import default_llm
    from planner_agent import PlannerGraph

    if LIMIT:
        items = items[:LIMIT]
    real = default_llm()
    override = os.environ.get("LIVE_PLANNER_MODEL_ID")
    if override:
        real.model_id = override
    bedrock_totals = {"prompt_tokens": 0, "completion_tokens": 0, "calls": 0}
    if PROVIDER == "bedrock":
        _ = real.llm  # build the lazy client, then wrap it to count tokens
        real._llm = UsageProxy(real._llm, bedrock_totals)
    totals = bedrock_totals if PROVIDER == "bedrock" else getattr(real, "usage_totals", None)
    rec = Recorder(real)
    planner = PlannerGraph(llm=rec)
    results, latencies = [], []

    def snapshot(stopped=None):
        scored = [r for r in results if not r["infra_fail"]]
        lat = sorted(latencies)
        return {
            "model": rec.model_id, "provider": PROVIDER, "reps": reps, "tag": TAG,
            "queries_done": len(results), "infra_failed_queries": len(results) - len(scored),
            "majority_correct": sum(r["majority_ok"] for r in scored),
            "runs_correct": sum(r["correct_runs"] for r in scored),
            "runs_total": sum(len(r["runs"]) for r in scored),
            "llm_calls": rec.calls, "avg_latency_s": round(rec.seconds / max(rec.calls, 1), 3),
            "latency_p50_s": lat[len(lat) // 2] if lat else None,
            "usage_totals": dict(totals) if totals else None,
            "spend_usd_conservative": round(spend(totals), 4) if SPEND_CAP else None,
            "stopped_early": stopped,
        }

    stopped = None
    for n, q in enumerate(items, 1):
        if SPEND_CAP and spend(totals) >= SPEND_CAP:
            stopped = f"spend cap {SPEND_CAP} reached before query {n}"
            break
        accepted = [set(s) for s in q["accepted"]]
        runs, infra_fail = [], False
        for _ in range(reps):
            run = None
            for attempt in range(INFRA_RETRIES):
                REAL_SLEEP(PACE_SECONDS)
                before = dict(totals) if totals else {}
                t0 = time.perf_counter()
                got = {t["agent"] for t in planner.handle(q["query"]).subtasks}
                wall = time.perf_counter() - t0
                if not rec.failed:
                    run = {
                        "agents": sorted(got), "latency_s": round(wall, 3),
                        "usage": {k: v - before.get(k, 0) for k, v in (totals or {}).items()},
                    }
                    latencies.append(run["latency_s"])
                    break
                REAL_SLEEP(15 * (attempt + 1))
            if run is None:
                infra_fail = True
                break
            runs.append(run)
        correct = sum(set(r["agents"]) in accepted for r in runs)
        row = {k: q.get(k) for k in carry_keys}
        row.update({
            "query": q["query"], "accepted": q["accepted"], "expected": q["expected"],
            "runs": runs, "correct_runs": correct,
            "majority_ok": bool(runs) and correct * 2 > len(runs), "infra_fail": infra_fail,
        })
        results.append(row)
        if n % 20 == 0 or n == len(items):
            print(f"[progress] {n}/{len(items)} {json.dumps(snapshot())}", flush=True)
            out_path.write_text(json.dumps({"summary": snapshot(), "results": results}, indent=1))

    summary = snapshot(stopped)
    print("[summary]", json.dumps(summary))
    out_path.write_text(json.dumps({"summary": summary, "results": results}, indent=1))
    return summary


def safe_model_name(model_id):
    return model_id.replace("/", "_").replace(":", "_")
