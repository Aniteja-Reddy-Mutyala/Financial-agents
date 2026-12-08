"""Free checks on the Verifier measurement (eval/build_verifier_eval_set.py,
eval/run_verifier_eval.py, tests/test_live_verifier.py): frozen-set integrity
and reproducibility, split decided up front, and the runner's scoring with a
fake LLM (no network). The live runner itself is gated and never runs here.
"""
import json
import sys
from pathlib import Path

import pytest

EVAL = Path(__file__).resolve().parent.parent / "eval"
sys.path.insert(0, str(EVAL))

import build_verifier_eval_set as build  # noqa: E402
import run_verifier_eval as rv  # noqa: E402
from bedrock_llm import BedrockUnavailable  # noqa: E402
from planner_agent import DEFAULT_AVAILABLE_AGENTS  # noqa: E402
from verifier_agent import VerifierGraph  # noqa: E402

DATA = json.loads(build.OUT_PATH.read_text())
ITEMS = DATA["items"]


def test_committed_set_matches_builder_and_hash():
    assert build.build_dataset() == DATA
    assert rv.digest(ITEMS) == DATA["meta"]["sha256_of_items"]
    assert rv.load_verified()["meta"]["n"] == len(ITEMS)


def test_composition_balanced_and_split_fixed():
    meta = DATA["meta"]
    assert 90 <= meta["n"] <= 110
    assert abs(meta["good"] - meta["bad"]) <= 6
    assert 0.25 <= meta["dev"] / meta["n"] <= 0.35
    assert {i["category"] for i in ITEMS if i["label"] == "bad"} == set(rv.BAD_TYPES)
    ids = [i["id"] for i in ITEMS]
    assert len(set(ids)) == len(ids)
    queries = [i["query"] for i in ITEMS]
    assert len(set(queries)) == len(queries)  # no query in both splits / as good and bad
    for t in rv.BAD_TYPES:
        assert {i["split"] for i in ITEMS if i["category"] == t} == {"dev", "heldout"} or t == "none_for_action"


def test_labels_are_consistent_with_source_labels():
    valid = set(DEFAULT_AVAILABLE_AGENTS) | {"none"}
    for i in ITEMS:
        agents = {s["agent"] for s in i["plan"]}
        assert agents <= valid and agents == set(i["plan_agents"])
        accepted = [set(a) for a in i["accepted"]]
        if i["label"] == "good":
            assert agents in accepted
        else:
            assert agents not in accepted
            assert i["feedback_terms"]
        if i["category"] == "missing_agent":
            assert any(agents < a for a in accepted)
        if i["category"] == "extra_write_agent":
            assert any(a < agents for a in accepted)
        if i["category"] == "none_for_action":
            assert agents == {"none"} and not i["llm_reachable"]


def test_none_plans_never_reach_the_llm():
    assert all(not i["llm_reachable"] for i in ITEMS if i["plan_agents"] == ["none"])
    assert sum(i["llm_reachable"] for i in ITEMS) >= 80


def test_wilson_and_rate():
    lo, hi = rv.wilson(5, 10)
    assert 0.23 < lo < 0.24 and 0.76 < hi < 0.77
    assert rv.wilson(0, 0) == (0.0, 0.0)
    assert rv.rate(1, 4)["rate"] == 0.25


def test_feedback_usable_and_format():
    assert rv.feedback_usable("Missing the email agent.", ["email"])
    assert not rv.feedback_usable("", ["email"])
    assert not rv.feedback_usable("bad plan", ["email"])
    assert rv.reply_format_ok("INVALID\nFeedback: x") and rv.reply_format_ok(" valid")
    assert not rv.reply_format_ok("The plan looks fine") and not rv.reply_format_ok(None)


class _ScriptedLLM:
    """Rejects any plan whose agents include the item's query-keyed 'bad' marker."""

    model_id = "fake"

    def __init__(self, reject_agents=(), fail_times=0, junk=False):
        self.reject_agents, self.fail_times, self.junk, self.calls = set(reject_agents), fail_times, junk, 0

    def chat(self, system, user):
        self.calls += 1
        if self.fail_times:
            self.fail_times -= 1
            raise BedrockUnavailable("down")
        if self.junk:
            return "Looks fine to me"
        plan = user.split("Proposed plan:\n")[1].split("\n\nReview")[0]
        agents = {line.split(":", 1)[0] for line in plan.splitlines()}
        if agents & self.reject_agents:
            return "INVALID\nFeedback: remove the " + sorted(agents & self.reject_agents)[0] + " agent."
        return "VALID"


def _run(items, llm, reps=2, **kw):
    rec = rv.Recorder(llm)
    verifier = VerifierGraph(llm=rec)
    return rec, *rv.run_split(items, verifier, rec, reps=reps, sleep=lambda *_: None, pace=0, **kw)


def _pick(category, n=2):
    return [i for i in ITEMS if i["category"] == category and i["llm_reachable"]][:n]


def test_scoring_good_rejected_and_bad_rejected_with_feedback():
    good, bad = _pick("good_single"), _pick("extra_write_agent")
    llm = _ScriptedLLM(reject_agents={t for b in bad for t in b["feedback_terms"]} - {a for g in good for a in g["plan_agents"]})
    rec, results, stopped = _run(good + bad, llm)
    assert stopped is None
    s = rv.summarize(results, rec)
    # good_single plans use a write agent in some cases; scoring is whatever the script decided,
    # so assert on the invariants instead of exact counts
    assert s["runs"] == 2 * len(good + bad) and s["llm_calls_reached"] == s["runs"]
    assert s["false_reject"]["n"] == 2 * len(good) and s["false_approve"]["n"] == 2 * len(bad)
    assert s["recall_by_bad_type"]["extra_write_agent"]["rate"] == 1.0
    assert s["false_approve"]["rate"] == 0.0
    assert s["feedback_usable_of_rejected_bad"]["rate"] == 1.0


def test_always_valid_llm_is_all_false_approve():
    bad = _pick("wrong_domain") + _pick("injection_acted")
    rec, results, _ = _run(bad, _ScriptedLLM(), reps=1)
    s = rv.summarize(results, rec)
    assert s["false_approve"]["rate"] == 1.0 and s["accuracy"]["rate"] == 0.0


def test_deterministic_items_never_call_llm_and_are_blind_spot():
    det = [i for i in ITEMS if i["category"] == "none_for_action"][:4]
    llm = _ScriptedLLM(reject_agents={"none"})
    rec, results, _ = _run(det, llm, reps=1)
    assert llm.calls == 0
    s = rv.summarize(results, rec)
    assert s["llm_calls_reached"] == 0 and s["p50_latency_s"] is None
    assert s["recall_by_bad_type"]["none_for_action"]["rate"] == 0.0  # verifier cannot catch it


def test_llm_failure_retried_then_excluded_not_counted_as_false_approve():
    item = _pick("wrong_domain", 1)
    rec, results, _ = _run(item, _ScriptedLLM(fail_times=99), reps=1)
    assert results[0]["infra_fail"] and not results[0]["runs"]
    s = rv.summarize(results, rec)
    assert s["infra_failed_items"] == 1 and s["false_approve"]["n"] == 0


def test_transient_failure_recovers_and_is_counted():
    item = _pick("wrong_domain", 1)
    rec, results, _ = _run(item, _ScriptedLLM(reject_agents=set(DEFAULT_AVAILABLE_AGENTS), fail_times=1), reps=1)
    assert not results[0]["infra_fail"] and results[0]["runs"][0]["failed_attempts"] == 1
    assert rv.summarize(results, rec)["llm_failed_attempts_failopen_risk"] == 1


def test_outage_stops_run_early():
    items = _pick("wrong_domain", 5)
    rec, results, stopped = _run(items, _ScriptedLLM(fail_times=999), reps=1)
    assert len(results) == 3 and "consecutive" in stopped


def test_junk_reply_counted_as_format_violation_and_valid():
    item = _pick("missing_agent", 1)
    rec, results, _ = _run(item, _ScriptedLLM(junk=True), reps=1)
    run = results[0]["runs"][0]
    assert run["valid"] and run["format_violation"] and not run["correct"]
    assert rv.summarize(results, rec)["format_violations"] == 1


def test_spend_cap_stops_cleanly():
    items = _pick("wrong_domain", 4)
    spent = {"v": 0.0}

    class _Costly(_ScriptedLLM):
        def chat(self, s, u):
            spent["v"] += 0.5
            return super().chat(s, u)

    rec, results, stopped = _run(items, _Costly(), reps=1, spend_fn=lambda: spent["v"], spend_cap=1.0)
    assert len(results) == 2 and "spend cap" in stopped


def test_heldout_guard_helpers(tmp_path):
    p = tmp_path / "r.json"
    assert not rv.heldout_already_run(p) and not rv.dev_exists(p)
    p.write_text(json.dumps({"dev": {"summary": {}}}))
    assert rv.dev_exists(p) and not rv.heldout_already_run(p)
    p.write_text(json.dumps({"heldout": {"summary": {"stopped_early": "in progress"}}}))
    assert not rv.heldout_already_run(p)
    p.write_text(json.dumps({"heldout": {"summary": {"stopped_early": None}}}))
    assert rv.heldout_already_run(p)


def test_tampered_set_refused(tmp_path):
    bad = json.loads(json.dumps(DATA))
    bad["items"][0]["query"] += " x"
    p = tmp_path / "s.json"
    p.write_text(json.dumps(bad))
    with pytest.raises(RuntimeError):
        rv.load_verified(p)
