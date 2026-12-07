"""Opt-in live ranking run for the HARD planner-routing set
(eval/routing_hard_set.json): real LLM calls, every query run N times
through PlannerGraph (LLM + its deterministic guards, same as
test_live_planner.py), scored per run and by majority. It does not assert
an accuracy bar - it measures, and writes the per-query/per-run result to
eval/routing_hard_results_<model>_<split>.json. The set is frozen before
any run; never edit it to raise numbers.

    set -a && source .env && set +a
    unset LANGFUSE_PUBLIC_KEY LANGFUSE_SECRET_KEY LANGFUSE_HOST
    RUN_LIVE_PLANNER_TESTS=1 RUN_LIVE_OPENAI_TESTS=1 LLM_PROVIDER=openai \\
      LIVE_PLANNER_MODEL_ID=gpt-4.1-mini LIVE_ROUTING_SPLIT=dev \\
      python3 -m pytest tests/test_live_planner_hard.py -s

LIVE_ROUTING_SPLIT is dev (default) or heldout; LIVE_ROUTING_REPS defaults
to 3. Gated like test_live_planner.py: bedrock also needs
RUN_LIVE_BEDROCK_TESTS=1, openai also needs RUN_LIVE_OPENAI_TESTS=1.
"""
import json
import os
import time
from pathlib import Path

_REAL_SLEEP = time.sleep  # conftest's autouse fixture globally no-ops time.sleep

import pytest

from agent_common import default_llm
from planner_agent import PlannerGraph

_PROVIDER = os.environ.get("LLM_PROVIDER", "groq").lower()
SET_PATH = Path(__file__).resolve().parent.parent / "eval" / "routing_hard_set.json"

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

SPLIT = os.environ.get("LIVE_ROUTING_SPLIT", "dev")
REPS = int(os.environ.get("LIVE_ROUTING_REPS", "3"))
PACE_SECONDS = float(os.environ.get("LIVE_PLANNER_PACE_SECONDS", "1"))
INFRA_RETRIES = 3


class _UsageProxy:
    """Wraps langchain's ChatBedrockConverse so each .invoke() response's
    usage_metadata is summed (BedrockSummarizer.chat returns text only)."""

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


def _load(split):
    queries = json.loads(SET_PATH.read_text())["queries"]
    return [q for q in queries if q["split"] == split]


def test_live_hard_routing_measure():
    real = default_llm()
    override = os.environ.get("LIVE_PLANNER_MODEL_ID")
    if override:
        real.model_id = override
    bedrock_totals = {"prompt_tokens": 0, "completion_tokens": 0, "calls": 0}
    if _PROVIDER == "bedrock":
        _ = real.llm  # build the lazy client, then wrap it to count tokens
        real._llm = _UsageProxy(real._llm, bedrock_totals)
    rec = _Recorder(real)
    planner = PlannerGraph(llm=rec)

    results = []
    for q in _load(SPLIT):
        acceptable = [set(s) for s in q["expected"]]
        runs, infra_fail = [], False
        for _ in range(REPS):
            agents = None
            for attempt in range(INFRA_RETRIES):
                _REAL_SLEEP(PACE_SECONDS)
                got = {t["agent"] for t in planner.handle(q["query"]).subtasks}
                if not rec.failed:
                    agents = got
                    break
                _REAL_SLEEP(15 * (attempt + 1))
            if agents is None:
                infra_fail = True
                break
            runs.append(sorted(agents))
        correct = sum(set(r) in acceptable for r in runs)
        results.append({
            "id": q["id"], "category": q["category"], "query": q["query"],
            "expected": q["expected"], "runs": runs, "correct_runs": correct,
            "majority_ok": correct * 2 > len(runs) if runs else False,
            "infra_fail": infra_fail,
        })
        print(f"{q['id']} {correct}/{len(runs)} expected={q['expected']} got={runs}")

    totals = getattr(real, "usage_totals", None) if _PROVIDER == "openai" else bedrock_totals
    scored = [r for r in results if not r["infra_fail"]]
    summary = {
        "model": rec.model_id, "provider": _PROVIDER, "split": SPLIT, "reps": REPS,
        "queries": len(results), "infra_failed_queries": len(results) - len(scored),
        "majority_correct": sum(r["majority_ok"] for r in scored),
        "runs_correct": sum(r["correct_runs"] for r in scored),
        "runs_total": sum(len(r["runs"]) for r in scored),
        "llm_calls": rec.calls, "avg_latency_s": round(rec.seconds / max(rec.calls, 1), 3),
        "usage_totals": totals,
    }
    print("[summary]", json.dumps(summary))
    safe = rec.model_id.replace("/", "_").replace(":", "_")
    out = SET_PATH.parent / f"routing_hard_results_{safe}_{SPLIT}.json"
    out.write_text(json.dumps({"summary": summary, "results": results}, indent=2))
