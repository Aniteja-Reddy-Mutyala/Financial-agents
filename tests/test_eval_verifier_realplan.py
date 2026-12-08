"""Free checks for the real-plan Verifier eval (eval/build_verifier_realplan_set.py,
eval/run_verifier_realplan.py, tests/test_live_verifier_realplan.py): pool
selection, labelling from a FAKE Planner cache, split fixed up front, scoring
extras. No network, no cost; the live runner is gated and never runs here."""
import json
import sys
from pathlib import Path

import pytest

EVAL = Path(__file__).resolve().parent.parent / "eval"
sys.path.insert(0, str(EVAL))

import build_verifier_realplan_set as bp  # noqa: E402
import run_verifier_eval as rv  # noqa: E402
import run_verifier_realplan as rr  # noqa: E402
from verifier_agent import VerifierGraph  # noqa: E402

VERIFIER_QUERIES = {i["query"] for i in json.loads((EVAL / "verifier_eval_set.json").read_text())["items"]}


def _fake_cache(pool, bad_every=9):
    """What a Planner would return: the first accepted set, except every Nth
    query gets a wrong plan (a natural-looking error)."""
    cache = {}
    for n, rec in enumerate(pool):
        agents = list(rec["accepted"][0])
        if n % bad_every == bad_every - 1:
            agents = ["email"] if agents != ["email"] else ["case"]
        cache[rec["query"]] = {
            "subtasks": [{"agent": a, "task": f"{a}: do the {a} part, worded by the planner"} for a in agents],
            "used_fallback": False, "planner_failed": False,
        }
    return cache


def test_pool_is_disjoint_from_verifier_set_agreed_only_and_unique():
    pool = bp.select_pool()
    qs = [r["query"] for r in pool]
    assert len(set(qs)) == len(qs) >= 300
    assert not set(qs) & VERIFIER_QUERIES


def test_cheap_pool_is_a_prefix_of_the_full_pool_so_the_cache_is_reused():
    assert bp.select_pool(bp.CHEAP_POOL) == bp.select_pool()[: bp.CHEAP_POOL]
    cheap = bp.select_pool(bp.CHEAP_POOL)
    assert sum(any(len(a) > 1 for a in r["accepted"]) for r in cheap) >= 60  # all multi-agent items come first


def test_pool_order_is_deterministic():
    assert bp.select_pool(50) == bp.select_pool(50)


@pytest.mark.parametrize("agents,accepted,kind", [
    (["email"], [["email"]], None),
    (["case"], [["email"]], "wrong_domain"),
    (["email"], [["email", "calendar"]], "missing_agent"),
    (["email", "calendar", "case"], [["email", "calendar"]], "extra_agent"),
    (["none"], [["email"]], "none_for_action"),
    (["email"], [["none"]], "acted_on_none"),
    (["none"], [["none"], ["email"]], None),
])
def test_error_kind(agents, accepted, kind):
    assert bp.error_kind(agents, accepted) == kind


def test_build_from_fake_cache_labels_split_and_hash():
    pool = bp.select_pool(120)
    data = bp.build_dataset(_fake_cache(pool), pool)
    items, meta = data["items"], data["meta"]
    assert meta["n"] == len(items) == 120 and meta["good"] + meta["bad"] == 120
    assert meta["sha256_of_items"] == rv.digest(items)
    for i in items:
        agents = set(i["plan_agents"])
        assert (agents in [set(a) for a in i["accepted"]]) == (i["label"] == "good")
        assert i["label"] == "good" or i["feedback_terms"]
        assert i["plan"] and all(s["agent"] in agents for s in i["plan"])
    assert 0.25 <= meta["dev"] / meta["n"] <= 0.35
    assert data == bp.build_dataset(_fake_cache(pool), pool)  # reproducible byte for byte
    assert meta["multi_agent_plans"] >= 1 and meta["bad"] >= 1


def test_split_is_hash_ordered_within_category():
    import hashlib

    pool = bp.select_pool(120)
    items = bp.build_dataset(_fake_cache(pool), pool)["items"]
    h = lambda i: hashlib.sha256(i["query"].encode()).hexdigest()  # noqa: E731
    for cat in {i["category"] for i in items}:
        dev = [h(i) for i in items if i["category"] == cat and i["split"] == "dev"]
        held = [h(i) for i in items if i["category"] == cat and i["split"] == "heldout"]
        assert not dev or not held or max(dev) < min(held)


def test_fallback_plans_are_dropped_not_judged():
    pool = bp.select_pool(10)
    cache = _fake_cache(pool)
    cache[pool[0]["query"]]["planner_failed"] = True
    cache[pool[1]["query"]]["used_fallback"] = True
    del cache[pool[2]["query"]]
    data = bp.build_dataset(cache, pool)
    assert data["meta"]["n"] == 7 and data["meta"]["planner_fallback_dropped"] == 2


def test_none_plans_for_action_are_not_llm_reachable_and_good_multi_is():
    pool = [r for r in bp.select_pool() if len(r["accepted"][0]) > 1][:3]
    cache = _fake_cache(pool, bad_every=10_000)
    first = pool[0]["query"]
    cache[pool[1]["query"]]["subtasks"] = [{"agent": "none", "task": "not a request"}]
    data = bp.build_dataset(cache, pool)
    by_q = {i["query"]: i for i in data["items"]}
    assert by_q[first]["llm_reachable"] and by_q[first]["category"] == "real_good_multi"
    none_item = by_q[pool[1]["query"]]
    assert none_item["error_kind"] == "none_for_action" and not none_item["llm_reachable"]


class _RejectEveryMulti:
    """Rejects any plan with >1 agent with the synthetic-set artifact wording."""

    model_id = "fake"

    def chat(self, system, user):
        plan = user.split("Proposed plan:\n")[1].split("\n\nReview")[0]
        if len(plan.splitlines()) > 1:
            return "INVALID\nFeedback: The plan assigns the same request to every agent instead of splitting it."
        return "VALID"


def test_artifact_and_category_metrics_with_a_fake_verifier():
    pool = bp.select_pool(120)
    items = bp.build_dataset(_fake_cache(pool), pool)["items"]
    items = [i for i in items if i["llm_reachable"]]
    rec = rv.Recorder(_RejectEveryMulti())
    results, stopped = rv.run_split(items, VerifierGraph(llm=rec), rec, reps=2, sleep=lambda *_: None, pace=0)
    s = rr.summarize_realplan(results, rec)
    art = s["same_request_artifact"]
    assert stopped is None and art["good_multi_runs"] > 0
    assert art["good_multi_rejected"]["rate"] == 1.0 and art["rejected_with_same_request_feedback"]["rate"] == 1.0
    assert s["accuracy_by_category"]["real_good_multi"]["rate"] == 0.0
    assert s["accuracy_by_category"]["real_good_single"]["rate"] == 1.0
    assert rr.stop_rule(s) == "false-reject over 30%"


def test_stop_rule_passes_a_clean_summary():
    clean = {"format_violations": 0, "llm_calls_reached": 50, "false_reject": rv.rate(1, 40),
             "false_approve_llm_reachable": rv.rate(2, 10)}
    assert rr.stop_rule(clean) is None
    assert rr.stop_rule({**clean, "format_violations": 9}) == "format violations over 10%"
    assert rr.stop_rule({**clean, "false_approve_llm_reachable": rv.rate(8, 10)}).startswith("false-approve")


def test_load_verified_refuses_tampered_set(tmp_path):
    pool = bp.select_pool(30)
    data = bp.build_dataset(_fake_cache(pool), pool)
    data["items"][0]["query"] += " x"
    p = tmp_path / "s.json"
    p.write_text(json.dumps(data))
    with pytest.raises(RuntimeError):
        rv.load_verified(p)


def test_caps_keep_all_bad_and_multi_and_trim_singles():
    pool = bp.select_pool()
    cache = _fake_cache(pool)
    full = bp.build_dataset(cache, pool)
    capped = bp.build_dataset(cache, pool, caps={"real_good_single": 20, "real_good_none": 5})
    count = lambda d, c: sum(i["category"] == c for i in d["items"])  # noqa: E731
    assert count(capped, "real_good_single") == 20 and count(capped, "real_good_none") == 5
    assert count(capped, "real_bad") == count(full, "real_bad")
    assert count(capped, "real_good_multi") == count(full, "real_good_multi")
    assert capped == bp.build_dataset(cache, pool, caps={"real_good_single": 20, "real_good_none": 5})
