"""GitHub #14: "Do we need a risk analysis for our health IT systems?" is short, has the word IT and no domain word,
so the compliance agent used to ask for clarification. A validated security_rule tag keeps it on the plan route;
everything else about the clarify route is unchanged. Free, no network."""
from agents import route_after_classify

Q = "Do we need a risk analysis for our health IT systems?"


def test_without_the_tag_the_short_question_still_goes_to_clarify():
    assert route_after_classify({"query": Q}) == "clarify"


def test_validated_tag_sends_it_to_plan():
    assert route_after_classify({"query": Q, "fact_kind": "security_rule"}) == "plan"


def test_other_kinds_do_not_bypass_clarify():
    assert route_after_classify({"query": Q, "fact_kind": "retention"}) == "clarify"
    assert route_after_classify({"query": "how long do we keep them", "fact_kind": "retention"}) == "clarify"


def test_bank_wording_turns_the_tag_off_so_clarify_still_applies():
    q = "Is it needed for our customers?"
    assert route_after_classify({"query": q, "fact_kind": "security_rule"}) == "clarify"
