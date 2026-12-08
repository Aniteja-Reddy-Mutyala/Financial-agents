"""Offline checks for eval/run_reasoning_grid.py with fake LLMs (no billed calls)."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "eval"))
import run_reasoning_grid as g  # noqa: E402


class _Fake:
    model_id = "fake"

    def __init__(self, replies):
        self.replies = replies
        self.n = 0
        self.usage_totals = {"prompt_tokens": 0, "completion_tokens": 0, "calls": 0,
                             "cache_write_5m_tokens": 0, "cache_write_1h_tokens": 0, "cache_read_tokens": 0}

    def chat(self, system, user):
        self.n += 1
        self.usage_totals["prompt_tokens"] += 100
        self.usage_totals["completion_tokens"] += 10
        r = self.replies
        return r(user) if callable(r) else r


ITEMS = [
    {"id": "a", "query": "what is the CTR threshold", "accepted": [["compliance"]]},
    {"id": "b", "query": "book a meeting with Jane tomorrow at 3pm", "accepted": [["calendar"]]},
]


def _planner(level):
    # Wrong on "b" at every level (routes to compliance); right on "a".
    return _Fake("compliance: answer the question")


def test_wilson_and_sign_test():
    assert g.wilson(0, 0) == (0.0, 0.0)
    lo, hi = g.wilson(111, 120)
    assert 0.86 < lo < 0.87 and 0.95 < hi < 0.97
    assert g.sign_test_p(0, 0) == 1.0
    assert g.sign_test_p(5, 0) == pytest.approx(0.0625)


def test_grid_end_to_end_with_fakes(monkeypatch):
    monkeypatch.setattr(g.time, "sleep", lambda s: None)
    cache = {"plans": {}, "verdicts": {}, "retries": {}}
    g.run_plan(ITEMS, _planner, cache)
    assert set(cache["plans"]) == set(g.LEVELS)
    assert cache["plans"]["off"]["a"]["correct"] and not cache["plans"]["off"]["b"]["correct"]

    # Verifier: off approves everything, low/medium reject the bad plan only.
    def verifier(level):
        if level == "off":
            return _Fake("VALID")
        return _Fake(lambda user: "INVALID\nFeedback: use calendar" if "meeting" in user else "VALID")

    g.run_judge(ITEMS, verifier, cache)
    # identical plans across planner levels are judged once per verifier level
    assert all(len(v) == 2 for v in cache["verdicts"].values())

    def planner2(level):
        return _Fake(lambda user: "calendar: book it" if "rejected" in user.lower() or "feedback" in user.lower() or "use calendar" in user else "compliance: answer the question")

    g.run_retry(ITEMS, planner2, verifier, cache)
    res = g.analyze(ITEMS, cache)
    off_off, off_med = res["table"]["off/off"], res["table"]["off/medium"]
    assert off_off["planner_acc"][0] == 1 and off_off["false_approve"][:2] == (1, 1)
    assert off_off["final_correct"][0] == 1 and off_off["retries"] == 0
    assert off_med["false_approve"][:2] == (0, 1) and off_med["false_reject"][:2] == (0, 1)
    # real loop: rejected, re-planned with feedback, rejected again (fake always
    # rejects "meeting" queries), cap of 2 reached, last plan dispatched anyway
    assert off_med["retries"] == 2 and off_med["final_correct"][0] == 2
    assert res["paired_vs_off_medium"]["off/off"]["worse"] == 1
    assert res["total_cache_spend_usd"] > 0


def test_spend_cap_stops_before_the_next_call():
    cache = {"plans": {}, "verdicts": {}, "retries": {}}
    with pytest.raises(g.SpendCapReached):
        g.run_plan(ITEMS, _planner, cache, cap=1e-9)
    # first call is blocked only once spend >= cap; with empty cache it runs one, then stops
    assert sum(len(v) for v in cache["plans"].values()) <= 1


def test_infra_failure_is_excluded_not_counted(monkeypatch):
    monkeypatch.setattr(g.time, "sleep", lambda s: None)

    class _Down(_Fake):
        def chat(self, *a):
            from anthropic_llm import AnthropicUnavailable

            raise AnthropicUnavailable("down")

    cache = {"plans": {}, "verdicts": {}, "retries": {}}
    g.run_plan(ITEMS, lambda lv: _Down("x"), cache, levels=("off",))
    # PlannerGraph never raises (it falls back), but the Timed wrapper saw the failure
    assert all(e["infra_fail"] for e in cache["plans"]["off"].values())
    assert g.analyze(ITEMS, cache)["table"]["off/off"]["n"] == 0


def test_empty_feedback_still_makes_a_fresh_retry_call_per_attempt():
    cache = {"plans": {}, "verdicts": {}, "retries": {}}
    item = [ITEMS[0]]
    g.run_plan(item, _planner, cache, levels=("off",))
    g.run_judge(item, lambda lv: _Fake("INVALID"), cache, levels=("off",))
    g.run_retry(item, _planner, lambda lv: _Fake("INVALID"), cache)
    assert len(cache["retries"]["off"]) == 2  # attempts 1 and 2, not collapsed by the empty feedback
