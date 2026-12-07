"""Opt-in live measurement on the frozen REALISTIC routing set
(eval/routing_realistic_set.json, 300 queries): real LLM calls, every query
run REPS times through PlannerGraph (LLM + its deterministic guards). A run
is correct if the planned agent SET equals any set in the item's `accepted`.
Measures only - no accuracy assertion - and writes per-run results
(agent set, latency, tokens) to eval/routing_realistic_results_<model>.json.
The set is frozen before any run; never edit it to raise numbers. The set's
sha256_of_items must still match before anything is called.

    set -a && source .env && set +a
    unset LANGFUSE_PUBLIC_KEY LANGFUSE_SECRET_KEY LANGFUSE_HOST
    RUN_LIVE_PLANNER_TESTS=1 RUN_LIVE_OPENAI_TESTS=1 LLM_PROVIDER=openai \\
      LIVE_PLANNER_MODEL_ID=gpt-5-nano python3 -m pytest tests/test_live_planner_realistic.py -s

LIVE_ROUTING_REPS defaults to 3; LIVE_ROUTING_LIMIT=N runs only the first N
queries (cost probes). Gated like test_live_planner_hard.py.
"""
import hashlib
import json
import os
import time
from pathlib import Path

_REAL_SLEEP = time.sleep  # conftest's autouse fixture globally no-ops time.sleep

import pytest

from agent_common import default_llm
from planner_agent import PlannerGraph

_PROVIDER = os.environ.get("LLM_PROVIDER", "groq").lower()
SET_PATH = Path(__file__).resolve().parent.parent / "eval" / "routing_realistic_set.json"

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
]

REPS = int(os.environ.get("LIVE_ROUTING_REPS", "3"))
LIMIT = int(os.environ.get("LIVE_ROUTING_LIMIT", "0"))
PACE_SECONDS = float(os.environ.get("LIVE_PLANNER_PACE_SECONDS", "0.1"))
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
        self.last_seconds = 0.0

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
            self.last_seconds = time.perf_counter() - start
            self.seconds += self.last_seconds


@pytest.fixture(autouse=True)
def _real_sleep(monkeypatch):
    monkeypatch.setattr("retry_utils.time.sleep", _REAL_SLEEP)


def _load_verified():
    data = json.loads(SET_PATH.read_text())
    digest = hashlib.sha256(json.dumps(data["items"], sort_keys=True).encode()).hexdigest()
    expected = data["meta"]["sha256_of_items"]
    print(f"[set] sha256_of_items={digest} meta={expected} match={digest == expected}")
    assert digest == expected, "frozen set was modified - refusing to run"
    return data["items"]


def test_live_realistic_routing_measure():
    items = _load_verified()
    if LIMIT:
        items = items[:LIMIT]
    real = default_llm()
    override = os.environ.get("LIVE_PLANNER_MODEL_ID")
    if override:
        real.model_id = override
    bedrock_totals = {"prompt_tokens": 0, "completion_tokens": 0, "calls": 0}
    if _PROVIDER == "bedrock":
        _ = real.llm  # build the lazy client, then wrap it to count tokens
        real._llm = _UsageProxy(real._llm, bedrock_totals)
    totals = real.usage_totals if _PROVIDER == "openai" else bedrock_totals
    rec = _Recorder(real)
    planner = PlannerGraph(llm=rec)
    safe = rec.model_id.replace("/", "_").replace(":", "_")
    suffix = f"_limit{LIMIT}" if LIMIT else ""
    out = SET_PATH.parent / f"routing_realistic_results_{safe}{suffix}.json"

    def snapshot():
        scored = [r for r in results if not r["infra_fail"]]
        return {
            "model": rec.model_id, "provider": _PROVIDER, "reps": REPS,
            "queries_done": len(results), "infra_failed_queries": len(results) - len(scored),
            "majority_correct": sum(r["majority_ok"] for r in scored),
            "runs_correct": sum(r["correct_runs"] for r in scored),
            "runs_total": sum(len(r["runs"]) for r in scored),
            "llm_calls": rec.calls, "avg_latency_s": round(rec.seconds / max(rec.calls, 1), 3),
            "usage_totals": dict(totals) if totals else None,
        }

    results = []
    for n, q in enumerate(items, 1):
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
                        "prompt_tokens": (totals or {}).get("prompt_tokens", 0) - before.get("prompt_tokens", 0),
                        "completion_tokens": (totals or {}).get("completion_tokens", 0) - before.get("completion_tokens", 0),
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
            "persona": q["persona"], "query": q["query"], "accepted": q["accepted"],
            "runs": runs, "correct_runs": correct,
            "majority_ok": bool(runs) and correct * 2 > len(runs), "infra_fail": infra_fail,
        })
        if n % 25 == 0 or n == len(items):
            print(f"[progress] {n}/{len(items)} {json.dumps(snapshot())}", flush=True)
            out.write_text(json.dumps({"summary": snapshot(), "results": results}, indent=1))

    summary = snapshot()
    print("[summary]", json.dumps(summary))
    out.write_text(json.dumps({"summary": summary, "results": results}, indent=1))
