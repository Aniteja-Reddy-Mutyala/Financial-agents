"""GitHub #15: a subpoena / court order / discovery request for patient records also searches 164.512(e)'s own
wording (the ~100-chunk section otherwise loses to 164.520 and 160.520/160.314). Free: fake retriever."""
import pytest

from agents import LEGAL_PROCESS_QUERY, legal_process_cue, planner_node, retriever_node

HIPAA = {"intent": "hipaa_privacy_security", "has_signal": True, "description": "d", "confidence": 0.5}


@pytest.mark.parametrize("q,expected", [
    ("A subpoena arrived for a former patient's therapy file. What must the clinic receive first?", True),
    ("A judge ordered us to produce a patient's chart. How much can we disclose?", True),
    ("May a health plan release member information in response to a discovery request in a lawsuit?", True),
    ("Can protected health information be released to a grand jury?", True),
    # legal process but not about patient data / patient data but no legal process
    ("A customer's bank records were subpoenaed. Can we hand them over?", False),
    ("Who can see a patient's record?", False),
    ("How long must we keep patient records?", False),
    ("", False),
    (None, False),
])
def test_legal_process_cue(q, expected):
    assert legal_process_cue(q) is expected


def _state(q, intent=HIPAA):
    return {"query": q, "intent": intent, "trace": []}


def test_planner_adds_the_legal_process_search_for_hipaa():
    plan = planner_node(_state("Is a subpoena signed only by a clerk enough to disclose a patient's treatment notes?"))["plan"]
    assert plan["extra_query"] == LEGAL_PROCESS_QUERY and plan["top_k"] == 5


def test_planner_does_not_add_it_for_other_intents_or_plain_queries():
    bsa = {"intent": "info_sharing", "has_signal": True, "description": "d", "confidence": 0.5}
    plan = planner_node(_state("We got a subpoena for a patient's chart. Can we release it?", intent=bsa))["plan"]
    assert plan["extra_query"] != LEGAL_PROCESS_QUERY
    plan = planner_node(_state("Who can see a patient's record?"))["plan"]
    assert plan["extra_query"] == "" and plan["top_k"] == 3


class _Ret:
    def __init__(self):
        self.calls = []

    def search(self, query, top_k=3, prefer=(), demote=()):
        self.calls.append(query)
        ids = [("45 CFR 164.512", 0.8)] if query == LEGAL_PROCESS_QUERY else [("45 CFR 164.520", 0.7), ("45 CFR 160.520", 0.6), ("45 CFR 160.314", 0.5)]
        return [{"chunk_id": s, "source_id": s, "title": "t", "text": "x", "score": sc} for s, sc in ids][:top_k]


def test_retriever_node_surfaces_164_512_and_stays_bounded():
    q = "A subpoena arrived for a former patient's therapy file. What must the clinic receive first?"
    plan = planner_node(_state(q))["plan"]
    ev = retriever_node({"query": q, "plan": plan, "intent": HIPAA, "trace": []}, retriever=_Ret())["evidence"]
    ids = [h["source_id"] for h in ev]
    assert ids[0] == "45 CFR 164.512" and len(ids) == len(set(ids)) <= 5
