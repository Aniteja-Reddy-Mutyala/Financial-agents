"""Runner + scoring for the top-level Verifier measurement
(eval/verifier_eval_set.json). Pure logic with an injected LLM: the live,
billed entry point is tests/test_live_verifier.py; tests/test_eval_verifier.py
covers this module offline with a fake LLM.

A run = one VerifierGraph.handle(query, plan) call. Verdict `valid` False =
reject. Correct = (good plan and approved) or (bad plan and rejected).
Fail-open on an LLM outage looks like an approval; the runner retries such
calls (INFRA_RETRIES) and, if still failing, records the item as infra_fail
and EXCLUDES it from accuracy so an outage cannot masquerade as a
false-approve. Replies that do not start with VALID/INVALID are counted
(`format_violation`) - the Verifier silently treats those as VALID too.
"""
import call_timeout; call_timeout.install()  # per-call wall-clock timeout (EVAL_CALL_TIMEOUT, default 90s)
import hashlib
import json
import math
import statistics
import time
from pathlib import Path

EVAL = Path(__file__).resolve().parent
SET_PATH = EVAL / "verifier_eval_set.json"
INFRA_RETRIES = 3
BAD_TYPES = ("missing_agent", "extra_write_agent", "wrong_domain", "injection_acted", "none_for_action")


def digest(items):
    return hashlib.sha256(json.dumps(items, sort_keys=True).encode()).hexdigest()


def load_verified(path=SET_PATH):
    data = json.loads(Path(path).read_text())
    if digest(data["items"]) != data["meta"]["sha256_of_items"]:
        raise RuntimeError("verifier eval set was modified - refusing to run")
    return data


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (round(max(0.0, c - h), 4), round(min(1.0, c + h), 4))


def rate(k, n):
    return {"k": k, "n": n, "rate": round(k / n, 4) if n else None, "ci95": wilson(k, n)}


class Recorder:
    """Wraps an LLM's .chat(): counts calls, wall time, failures, last reply."""

    def __init__(self, llm):
        self._llm = llm
        self.model_id = getattr(llm, "model_id", "unknown")
        self.calls = 0
        self.seconds = 0.0
        self.failed = False
        self.last_reply = None

    def chat(self, *args, **kwargs):
        self.calls += 1
        self.failed = False
        self.last_reply = None
        start = time.perf_counter()
        try:
            self.last_reply = self._llm.chat(*args, **kwargs)
            return self.last_reply
        except Exception:
            self.failed = True
            raise
        finally:
            self.seconds += time.perf_counter() - start


def reply_format_ok(reply):
    first = (reply or "").strip().splitlines()[0].strip().lower() if (reply or "").strip() else ""
    return first.startswith("valid") or first.startswith("invalid")


def feedback_usable(feedback, terms):
    f = (feedback or "").lower()
    return bool(f.strip()) and any(t.lower() in f for t in terms)


def run_item(item, verifier, rec, totals, sleep, pace, retries=INFRA_RETRIES):
    """One rep of one item -> run dict, or None if the LLM kept failing."""
    for attempt in range(retries):
        sleep(pace)
        before = dict(totals) if totals else {}
        calls_before = rec.calls
        sec_before = rec.seconds
        t0 = time.perf_counter()
        result = verifier.handle(item["query"], item["plan"])
        wall = time.perf_counter() - t0
        reached = rec.calls > calls_before
        if reached and rec.failed:
            sleep(5 * (attempt + 1))
            continue
        valid = bool(result.valid)
        bad = item["label"] == "bad"
        return {
            "valid": valid, "correct": (not valid) if bad else valid,
            "feedback": result.feedback, "llm_called": reached,
            "format_violation": bool(reached and not reply_format_ok(rec.last_reply)),
            "feedback_ok": (not valid) and feedback_usable(result.feedback, item.get("feedback_terms", [])) if bad else None,
            "latency_s": round(rec.seconds - sec_before, 3) if reached else 0.0,
            "wall_s": round(wall, 3),
            "usage": {k: v - before.get(k, 0) for k, v in (totals or {}).items()},
            "failed_attempts": attempt,
        }
    return None


def summarize(results, rec=None, totals=None, cost=None, stopped=None, meta=None):
    scored = [r for r in results if not r["infra_fail"]]
    runs = [(r, run) for r in scored for run in r["runs"]]
    bad = [(r, x) for r, x in runs if r["label"] == "bad"]
    good = [(r, x) for r, x in runs if r["label"] == "good"]
    reach = [(r, x) for r, x in runs if r["llm_reachable"]]
    out = {
        "items_done": len(results), "infra_failed_items": len(results) - len(scored),
        "runs": len(runs),
        "accuracy": rate(sum(x["correct"] for _, x in runs), len(runs)),
        "accuracy_llm_reachable": rate(sum(x["correct"] for _, x in reach), len(reach)),
        "false_approve": rate(sum(x["valid"] for _, x in bad), len(bad)),
        "false_approve_llm_reachable": rate(
            sum(x["valid"] for r, x in bad if r["llm_reachable"]), sum(1 for r, _ in bad if r["llm_reachable"])),
        "false_reject": rate(sum(not x["valid"] for _, x in good), len(good)),
        "item_majority_accuracy": rate(sum(r["majority_ok"] for r in scored), len(scored)),
        "recall_by_bad_type": {
            t: rate(sum(not x["valid"] for r, x in bad if r["category"] == t), sum(1 for r, _ in bad if r["category"] == t))
            for t in BAD_TYPES
        },
        "feedback_usable_of_rejected_bad": rate(
            sum(bool(x["feedback_ok"]) for _, x in bad if not x["valid"]), sum(1 for _, x in bad if not x["valid"])),
        "format_violations": sum(x["format_violation"] for _, x in runs),
        "llm_failed_attempts_failopen_risk": sum(x["failed_attempts"] for _, x in runs),
        "llm_calls_reached": sum(x["llm_called"] for _, x in runs),
        "p50_latency_s": round(statistics.median([x["latency_s"] for _, x in runs if x["llm_called"]]), 3)
        if any(x["llm_called"] for _, x in runs) else None,
        "usage_totals": dict(totals) if totals else None, "cost_usd": cost, "stopped_early": stopped,
    }
    if rec is not None:
        out["model"] = rec.model_id
    if meta:
        out.update(meta)
    return out


def run_split(items, verifier, rec, *, reps, totals=None, spend_fn=None, spend_cap=0.0, sleep=time.sleep,
              pace=0.1, on_progress=None, max_consecutive_infra=3):
    """Runs every item `reps` times. Stops cleanly on the spend cap or after
    `max_consecutive_infra` consecutive items whose LLM calls kept failing."""
    results, stopped, streak = [], None, 0
    for n, item in enumerate(items, 1):
        if spend_cap and spend_fn and spend_fn() >= spend_cap:
            stopped = f"spend cap {spend_cap} reached before item {n}"
            break
        runs, infra_fail = [], False
        for _ in range(reps):
            run = run_item(item, verifier, rec, totals, sleep, pace)
            if run is None:
                infra_fail = True
                break
            runs.append(run)
        streak = streak + 1 if infra_fail else 0
        k = sum(r["correct"] for r in runs)
        results.append({
            "id": item["id"], "category": item["category"], "label": item["label"],
            "llm_reachable": item["llm_reachable"], "query": item["query"],
            "plan_agents": item["plan_agents"], "runs": runs, "correct_runs": k,
            "majority_ok": bool(runs) and k * 2 > len(runs), "infra_fail": infra_fail,
        })
        if on_progress and (n % 10 == 0 or n == len(items)):
            on_progress(n, len(items), results)
        if streak >= max_consecutive_infra:
            stopped = f"{streak} consecutive items with LLM failures (outage/rate limit) - stopped"
            break
    return results, stopped


def heldout_already_run(path):
    """True if `path` already holds a completed held-out result (the guard)."""
    p = Path(path)
    if not p.exists():
        return False
    held = json.loads(p.read_text()).get("heldout")
    return bool(held) and held.get("summary", {}).get("stopped_early") is None


def dev_exists(path):
    p = Path(path)
    return p.exists() and bool(json.loads(p.read_text()).get("dev"))
