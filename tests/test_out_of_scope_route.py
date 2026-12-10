"""GitHub #35: a question about ONLY a framework the knowledge base does not cover (CCPA, GDPR, ...) gets the static
scope reply, never a retrieval, an LLM call, or a BSA answer after the scope note. Pure functions, no AWS."""
import pytest

from agents import ComplianceAgentGraph, out_of_scope_node, route_after_classify
from regime_scope import names_a_regime


@pytest.mark.parametrize("q", [
    "whats the retention period for customer records under CCPA",
    "GDPR fines for banks",
    "what does SOC 2 require for access reviews",
])
def test_framework_only_question_is_routed_to_the_static_scope_reply(q):
    assert route_after_classify({"query": q}) == "out_of_scope"


@pytest.mark.parametrize("q", [
    "How does CCPA compare to HIPAA on patient record retention",   # a covered regime is named
    "GDPR breach notification vs the SAR filing deadline",
    "does GDPR apply to our patient breach",                          # health-data content cue
    "how long to keep records under SOX",                              # no out-of-scope framework at all
])
def test_a_question_that_also_names_a_covered_regime_keeps_the_normal_path(q):
    assert route_after_classify({"query": q}) == "plan"


def test_out_of_scope_node_is_static_and_carries_the_scope_note():
    out = out_of_scope_node({"query": "retention period under CCPA", "trace": []})
    assert "CCPA/CPRA" in out["answer"] and "not covered" in out["answer"]
    assert out["evidence"] == [] and out["verification"]["grounded"] is False
    assert "31 CFR" not in out["answer"] and "five years" not in out["answer"]


def test_names_a_regime_fails_open():
    assert names_a_regime(None) is False
    assert names_a_regime("cash deposits") is True


def test_whole_graph_makes_no_retrieval_or_llm_call_for_a_framework_only_question():
    class Boom:
        model_id = "boom"

        def search(self, *a, **k):
            raise AssertionError("retriever must not be called")

        def summarize(self, *a, **k):
            raise AssertionError("llm must not be called")

        respond_ungrounded = summarize

    g = ComplianceAgentGraph(llm=Boom(), retriever=Boom())
    res = g.handle("whats the retention period for customer records under CCPA")
    assert "not covered" in res.answer and "31 CFR" not in res.answer
