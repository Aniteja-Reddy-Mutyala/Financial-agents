"""GitHub #14: questions about PROTECTING health data held ELECTRONICALLY also search each Security Rule
standard family (164.308 / .310 / .312) by its own wording. Free: fake retriever, no embeddings."""
import pytest

from agents import SECURITY_RULE_QUERIES, planner_node, retriever_node, security_rule_cue

HIPAA = {"intent": "hipaa_privacy_security", "has_signal": True, "description": "d", "confidence": 0.5}


@pytest.mark.parametrize("q,expected", [
    ("How must a hospital protect electronic patient records?", True),
    ("What safeguards must a covered entity apply to ePHI?", True),
    ("What are a covered entity's obligations to guard patient health data stored on computers?", True),
    ("What security controls must a business associate implement for ePHI?", True),
    # privacy-rule questions: a disclosure/breach/retention word keeps the cue off
    ("Can a hospital disclose electronic patient records to the police?", False),
    ("A hospital had a breach of electronic patient records. Who do we tell?", False),
    ("How long must we retain electronic patient records?", False),
    # not about protecting / not electronic / not health data
    ("Who can see a patient's record?", False),
    ("How must a bank protect electronic customer records?", False),
    ("What safeguards does a clinic need for paper charts?", False),
    ("", False),
    (None, False),
])
def test_security_rule_cue(q, expected):
    assert security_rule_cue(q) is expected


def _state(q, intent=HIPAA, **extra):
    return {"query": q, "intent": intent, "trace": [], **extra}


def test_planner_adds_security_rule_searches_for_hipaa_cue():
    plan = planner_node(_state("How must a hospital protect electronic patient records?"))["plan"]
    assert plan["pillar_queries"] == SECURITY_RULE_QUERIES and plan["top_k"] == 5 and plan["extra_query"] == ""


def test_planner_leaves_other_queries_alone():
    plan = planner_node(_state("Who can see a patient's record?"))["plan"]
    assert plan["pillar_queries"] == () and plan["top_k"] == 3
    bsa = {"intent": "recordkeeping", "has_signal": True, "description": "d", "confidence": 0.5}
    plan = planner_node(_state("How must a bank protect electronic patient records?", intent=bsa))["plan"]
    assert plan["pillar_queries"] == ()


def test_planner_access_log_branch_still_wins():
    plan = planner_node(_state("Do we need a log of who accessed patient records stored electronically to protect them?"))["plan"]
    assert plan["pillar_queries"] == () and plan["extra_query"]  # ACCESS_LOG_QUERY, unchanged


class _Pillars:
    """Raw query: privacy sections. Each pillar query: its own Security Rule section first."""

    def __init__(self):
        self.calls = []

    def search(self, query, top_k=3, prefer=(), demote=()):
        self.calls.append((query, top_k))
        by_pillar = {SECURITY_RULE_QUERIES[0]: "45 CFR 164.308", SECURITY_RULE_QUERIES[1]: "45 CFR 164.310",
                     SECURITY_RULE_QUERIES[2]: "45 CFR 164.312"}
        if query in by_pillar:
            ids = [(by_pillar[query], 0.8), ("45 CFR 164.306", 0.6)]
        else:
            ids = [("45 CFR 164.530", 0.7), ("45 CFR 164.105", 0.65), ("45 CFR 164.306", 0.6), ("45 CFR 164.502", 0.5)]
        return [{"chunk_id": s, "source_id": s, "title": "t", "text": "x", "score": sc} for s, sc in ids][:top_k]


def test_retriever_node_surfaces_each_security_standard_and_stays_bounded():
    q = "How must a hospital protect electronic patient records?"
    out = planner_node(_state(q))
    ret = _Pillars()
    ev = retriever_node({"query": q, "plan": out["plan"], "intent": HIPAA, "trace": []}, retriever=ret)["evidence"]
    ids = [h["source_id"] for h in ev]
    assert {"45 CFR 164.308", "45 CFR 164.310", "45 CFR 164.312"} <= set(ids)
    assert len(ids) == len(set(ids)) <= 5
    assert [k for qq, k in ret.calls if qq in SECURITY_RULE_QUERIES] == [1, 1, 1]  # one best section per standard family


def test_retriever_node_without_cue_makes_one_search():
    q = "Who can see a patient's record?"
    out = planner_node(_state(q))
    ret = _Pillars()
    retriever_node({"query": q, "plan": out["plan"], "intent": HIPAA, "trace": []}, retriever=ret)
    assert len(ret.calls) == 1
