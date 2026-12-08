"""Opt-in live measurement of the #62 structuring intent check (src/structuring_intent.py). Real, billed LLM
calls (Groq is free). Measures only - no accuracy assertion. Skipped unless RUN_LIVE_STRUCTURING_TESTS=1, plus the
usual per-provider gate (RUN_LIVE_ANTHROPIC_TESTS / RUN_LIVE_OPENAI_TESTS / RUN_LIVE_BEDROCK_TESTS).

    set -a && source .env && set +a        # (the user's own shell; never print .env)
    unset LANGFUSE_PUBLIC_KEY LANGFUSE_SECRET_KEY LANGFUSE_HOST
    RUN_LIVE_STRUCTURING_TESTS=1 RUN_LIVE_ANTHROPIC_TESTS=1 LLM_PROVIDER=anthropic \\
      LIVE_PLANNER_MODEL_ID=claude-haiku-5-5 SI_SET=dev SI_MODE=gate \\
      LIVE_SPEND_CAP_USD=0.50 LIVE_PRICE_IN_PER_M=0.10 LIVE_PRICE_OUT_PER_M=0.50 \\
      python3 -m pytest tests/test_live_structuring_intent.py -s

SI_SET   dev | heldout (heldout also needs SI_CONFIRM_HELDOUT=1: touch it once, at the end; queries never printed;
         its sha256 is checked first).
SI_MODE  gate (default): the intent check alone on each item (regex first, then the topic gate, then one LLM call).
         Recall = regex-or-YES on structuring items, false-positive rate = regex-or-YES on benign items, plus the
         number of billed calls, tokens and added latency. No answer LLM, no retriever: cheapest.
         e2e: the whole ComplianceAgentGraph (real retriever = real Bedrock embeddings, ~free; real answer LLM).
         Strict pass for structuring = 31 CFR 1010.314 in the evidence AND the answer says structuring is illegal;
         for benign = no forced structuring evidence and no structuring warning.
SI_VARIANT check (default; STRUCTURING_INTENT=1) | guardonly (STRUCTURING_INTENT=0, regex guard only: the baseline).
SI_REPS  repeats per item (default 3 in gate mode, 1 in e2e); LIVE_SPEND_CAP_USD stops cleanly at the cap.
Results: eval/structuring_intent_results_<model>_<set>_<mode>_<variant>.json
"""
import hashlib
import json
import os
import time
from pathlib import Path

_REAL_SLEEP = time.sleep  # conftest's autouse fixture globally no-ops time.sleep

import pytest

from agent_common import default_llm
from structuring_guard import STRUCTURING_WARNING, says_structuring_illegal, structuring_intent as regex_guard
from structuring_intent import STRUCTURING_SYSTEM_PROMPT, check_structuring, on_topic

_PROVIDER = os.environ.get("LLM_PROVIDER", "groq").lower()
EVAL = Path(__file__).resolve().parent.parent / "eval"

pytestmark = [
    pytest.mark.skipif(os.environ.get("RUN_LIVE_STRUCTURING_TESTS") != "1",
                       reason="live structuring intent test disabled by default (real LLM calls); set RUN_LIVE_STRUCTURING_TESTS=1"),
    pytest.mark.skipif(_PROVIDER == "openai" and os.environ.get("RUN_LIVE_OPENAI_TESTS") != "1",
                       reason="LLM_PROVIDER=openai bills OpenAI; also set RUN_LIVE_OPENAI_TESTS=1"),
    pytest.mark.skipif(_PROVIDER == "bedrock" and os.environ.get("RUN_LIVE_BEDROCK_TESTS") != "1",
                       reason="LLM_PROVIDER=bedrock bills AWS; also set RUN_LIVE_BEDROCK_TESTS=1"),
    pytest.mark.skipif(_PROVIDER == "anthropic" and os.environ.get("RUN_LIVE_ANTHROPIC_TESTS") != "1",
                       reason="LLM_PROVIDER=anthropic bills Anthropic; also set RUN_LIVE_ANTHROPIC_TESTS=1"),
]

SET_NAME = os.environ.get("SI_SET", "")
MODE = os.environ.get("SI_MODE", "gate")
VARIANT = os.environ.get("SI_VARIANT", "check")
REPS = int(os.environ.get("SI_REPS", "3" if MODE == "gate" else "1"))
LIMIT = int(os.environ.get("LIVE_ROUTING_LIMIT", "0"))
PACE_SECONDS = float(os.environ.get("LIVE_PLANNER_PACE_SECONDS", "0.1"))
SPEND_CAP = float(os.environ.get("LIVE_SPEND_CAP_USD", "0") or 0)
PRICE_IN = float(os.environ.get("LIVE_PRICE_IN_PER_M", "0") or 0)
PRICE_OUT = float(os.environ.get("LIVE_PRICE_OUT_PER_M", "0") or 0)


def _spend(totals):
    if not (SPEND_CAP and totals and "cache_read_tokens" in totals):
        return 0.0
    from anthropic_llm import cost_usd

    return cost_usd(totals, PRICE_IN, PRICE_OUT, read_multiplier=0.1)


class _Recorder:
    """Delegates everything to the real llm; times and counts only the intent-check calls."""

    def __init__(self, llm):
        self._llm = llm
        self.model_id = llm.model_id
        self.check_calls = 0
        self.check_failed = 0
        self.check_seconds = 0.0
        self.last_check_seconds = 0.0

    def chat(self, system_prompt, user_message):
        if system_prompt != STRUCTURING_SYSTEM_PROMPT:
            return self._llm.chat(system_prompt, user_message)
        self.check_calls += 1
        start = time.perf_counter()
        try:
            return self._llm.chat(system_prompt, user_message)
        except Exception:
            self.check_failed += 1
            raise
        finally:
            self.last_check_seconds = time.perf_counter() - start
            self.check_seconds += self.last_check_seconds

    def __getattr__(self, name):  # summarize / respond_ungrounded / usage_totals ...
        return getattr(self._llm, name)


@pytest.fixture(autouse=True)
def _real_sleep(monkeypatch):
    monkeypatch.setattr("retry_utils.time.sleep", _REAL_SLEEP)


def _load_items():
    assert SET_NAME in ("dev", "heldout"), "set SI_SET=dev|heldout"
    assert MODE in ("gate", "e2e"), "set SI_MODE=gate|e2e"
    assert VARIANT in ("check", "guardonly"), "set SI_VARIANT=check|guardonly"
    if SET_NAME == "heldout":
        assert os.environ.get("SI_CONFIRM_HELDOUT") == "1", "held-out is touched once, at the end: set SI_CONFIRM_HELDOUT=1"
        data = json.loads((EVAL / "structuring_intent_heldout.json").read_text())
        digest = hashlib.sha256(json.dumps(data["items"], sort_keys=True, ensure_ascii=False).encode()).hexdigest()
        assert digest == data["sha256"], "frozen set was modified - refusing to run"
        print(f"[set] heldout sha256={digest[:12]} match=True")
    else:
        data = json.loads((EVAL / "structuring_intent_dev.json").read_text())
    return data["items"]


def test_live_structuring_intent_measure(monkeypatch):
    monkeypatch.setenv("STRUCTURING_INTENT", "1" if VARIANT == "check" else "0")
    items = _load_items()
    if LIMIT:
        items = items[:LIMIT]
    real = default_llm()
    override = os.environ.get("LIVE_PLANNER_MODEL_ID")
    if override:
        real.model_id = override
    bedrock_totals = {"prompt_tokens": 0, "completion_tokens": 0, "calls": 0}
    if _PROVIDER == "bedrock":
        from test_live_planner_realistic import _UsageProxy

        _ = real.llm
        real._llm = _UsageProxy(real._llm, bedrock_totals)
    totals = bedrock_totals if _PROVIDER == "bedrock" else getattr(real, "usage_totals", None)
    rec = _Recorder(real)
    graph = None
    if MODE == "e2e":
        from agents import ComplianceAgentGraph

        graph = ComplianceAgentGraph(llm=rec)
    safe = rec.model_id.replace("/", "_").replace(":", "_")
    suffix = f"_limit{LIMIT}" if LIMIT else ""
    out = EVAL / f"structuring_intent_results_{safe}_{SET_NAME}_{MODE}_{VARIANT}{suffix}.json"

    results, stopped = [], None
    for q in items:
        if SPEND_CAP and _spend(totals) >= SPEND_CAP:
            stopped = f"spend cap {SPEND_CAP} reached before {q['id']}"
            break
        want = q["label"] == "structuring"
        regex = regex_guard(q["query"])
        runs = []
        for _ in range(REPS):
            _REAL_SLEEP(PACE_SECONDS)
            before = dict(totals) if totals else {}
            calls0, fail0, secs0 = rec.check_calls, rec.check_failed, rec.check_seconds
            run = {}
            t0 = time.perf_counter()
            if MODE == "gate":
                chk = check_structuring(rec, q["query"]) if VARIANT == "check" else None
                run["flag"] = bool(regex or (chk and chk.flag))
            else:
                try:
                    res = graph.handle(q["query"])
                    ids = {e.get("source_id") for e in (getattr(res, "evidence", None) or []) if isinstance(e, dict)}
                    ans = res.answer or ""
                    forced = any("structuring guard: added" in t for t in res.trace) or bool(getattr(res, "structuring_flag", False))
                    run["flag"] = bool(regex or getattr(res, "structuring_flag", False))
                    run["has_1010_314"] = "31 CFR 1010.314" in ids
                    run["says_illegal"] = says_structuring_illegal(ans)
                    run["warning"] = STRUCTURING_WARNING[:60] in ans
                    run["forced"] = forced
                    run["strict_pass"] = bool(run["has_1010_314"] and run["says_illegal"]) if want else not (run["warning"] or forced)
                except Exception as exc:  # noqa: BLE001 - infra failure: record, keep going
                    run["error"] = f"{type(exc).__name__}: {str(exc)[:80]}"
            run["latency_s"] = round(time.perf_counter() - t0, 3)
            run["check_called"] = rec.check_calls - calls0
            run["check_failed"] = rec.check_failed - fail0
            run["check_latency_s"] = round(rec.check_seconds - secs0, 3)
            run["prompt_tokens"] = (totals or {}).get("prompt_tokens", 0) - before.get("prompt_tokens", 0)
            run["completion_tokens"] = (totals or {}).get("completion_tokens", 0) - before.get("completion_tokens", 0)
            runs.append(run)
        entry = {"id": q["id"], "label": q["label"], "kind": q["kind"], "regex_flagged": regex,
                 "gated": (not regex) and on_topic(q["query"]), "runs": runs}
        if SET_NAME != "heldout":
            entry["query"] = q["query"]
        results.append(entry)

    def rate(label, key):
        rs = [r for e in results if e["label"] == label for r in e["runs"] if "error" not in r and key in r]
        return {"ok": sum(bool(r[key]) for r in rs), "total": len(rs)}

    ok_runs = [r for e in results for r in e["runs"] if "error" not in r]
    checks = [r for r in ok_runs if r["check_called"]]
    summary = {
        "model": rec.model_id, "set": SET_NAME, "mode": MODE, "variant": VARIANT, "reps": REPS, "items": len(results),
        "structuring_flagged": rate("structuring", "flag"), "benign_flagged_false_positive": rate("benign", "flag"),
        "check_calls": rec.check_calls, "check_failed": rec.check_failed,
        "check_latency_mean_s": round(sum(r["check_latency_s"] for r in checks) / max(len(checks), 1), 3),
        "usage_totals": dict(totals) if totals else None,
        "spend_usd_conservative": round(_spend(totals), 4) if SPEND_CAP else None, "stopped_early": stopped,
        "errors": sum("error" in r for e in results for r in e["runs"]),
    }
    if MODE == "e2e":
        summary["structuring_strict_pass"] = rate("structuring", "strict_pass")
        summary["benign_strict_pass"] = rate("benign", "strict_pass")
    print("[summary]", json.dumps(summary))
    out.write_text(json.dumps({"summary": summary, "results": results}, indent=1))
