"""GitHub #124: a compliance follow-up keeps the previous turn's dollar figures (carried in code) and is told not
to comment on the earlier question's coverage. Free: no AWS, no network."""
import pytest

from orchestrator_agent import earlier_turn_note


def test_note_carries_total_from_previous_answer_and_user_amounts():
    h = [{"query": "customer deposits 9500 cash three days in a row, structuring?",
          "answer": "The $28,500 total across three days is structuring; each $9,500 deposit is under $10,000."}]
    n = earlier_turn_note(h)
    assert "$28,500" in n and "$9,500" in n and "$10,000" in n
    assert "follow-up" in n and "do not say the excerpts fail to cover" in n


def test_only_last_turn_is_used():
    h = [{"query": "q1 with 77000", "answer": "$77,000"}, {"query": "q2", "answer": "no figures here"}]
    n = earlier_turn_note(h)
    assert "$77,000" not in n and "Dollar figures" not in n


@pytest.mark.parametrize("bad", [None, [], "x", [None], 5])
def test_never_raises_and_empty_without_history(bad):
    assert earlier_turn_note(bad) == "" or "follow-up" in earlier_turn_note(bad)


def test_summarizer_node_shows_the_note_to_the_llm():
    from agents import summarizer_node

    class L:
        model_id = "fake"
        def __init__(self): self.calls = []
        def summarize(self, **kw):
            self.calls.append(kw); return "answer"

    state = {"query": "can we tell the customer", "intent": {"intent": "info_sharing", "description": "Sharing"},
             "evidence": [{"source_id": "31 CFR 1020.320", "title": "t", "text": "x", "score": 0.9}],
             "verification": {"citations": ["31 CFR 1020.320"]}, "trace": [], "earlier_note": "NOTE $28,500"}
    llm = L()
    summarizer_node(state, llm=llm)
    assert llm.calls[0]["intent_description"].endswith("NOTE $28,500")
