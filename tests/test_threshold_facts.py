"""threshold_facts.py - code-computed amount-vs-threshold facts. Free, no LLM."""
import json
import re
from pathlib import Path

import pytest

from agents import planner_node, retriever_node
from threshold_facts import THRESHOLD_FACTS, extract_amounts, meets, multi_amounts, multi_txn_note, threshold_block, threshold_facts

KB = json.loads((Path(__file__).resolve().parent.parent / "data" / "kb.json").read_text())
KB_TEXT = {e["id"]: re.sub(r"\s+", " ", e["text"]) for e in KB}


@pytest.mark.parametrize(
    "q,expected",
    [
        ("a $10,500 cash deposit", [10500.0]),
        ("$10,000.01 and $5k", [10000.01, 5000.0]),
        ("$10.5k deposit", [10500.0]),
        ("2 million dollars moved", [2_000_000.0]),
        ("12,000 dollars", [12000.0]),
        ("no money here", []),
        ("", []),
        (None, []),
    ],
)
def test_extract_amounts(q, expected):
    assert extract_amounts(q) == expected


@pytest.mark.parametrize(
    "amount,op,limit,expected",
    [
        (10_000.01, ">", 10_000, True),
        (10_000, ">", 10_000, False),
        (9_999.99, ">", 10_000, False),
        (3_000, ">=", 3_000, True),
        (2_999.99, ">=", 3_000, False),
        (5_000, ">=", 5_000, True),
    ],
)
def test_meets_strict_vs_inclusive(amount, op, limit, expected):
    assert meets(amount, op, limit) is expected


def test_meets_rejects_unknown_operator():
    with pytest.raises(ValueError):
        meets(1, "<", 2)


@pytest.mark.parametrize("fact", THRESHOLD_FACTS, ids=lambda f: f.concept)
def test_every_fact_quote_is_verbatim_in_the_kb(fact):
    """The table cannot drift from the KB: quote, amount and operator wording agree."""
    assert fact.section in KB_TEXT, fact.section
    assert fact.quote in KB_TEXT[fact.section]
    assert f"${fact.amount:,.0f}" in fact.quote
    # "or more"/"at least" are inclusive; "more than"/"exceeding"/"in excess of" are strict.
    inclusive = bool(re.search(r"or more|at least", fact.quote))
    assert (fact.op == ">=") == inclusive


def test_concepts_are_unique():
    assert len({f.concept for f in THRESHOLD_FACTS}) == len(THRESHOLD_FACTS)


def _one(q, ids):
    out = threshold_facts(q, ids)
    assert len(out) == 1, out
    return out[0]


def test_ctr_strictly_more_than_10000():
    ids = ["31 CFR 1010.311"]
    assert "threshold IS met" in _one("A $10,500 cash deposit - CTR?", ids)
    exact = _one("Does a $10,000 money order bought with cash need a CTR?", ids)
    assert "exactly $10,000" in exact and "NOT met" in exact
    assert "NOT met" in _one("a $9,999.99 cash deposit, CTR?", ids)
    assert "threshold IS met" in _one("a $10,000.01 cash deposit, CTR?", ids)


def test_sar_and_funds_transfer_are_inclusive():
    sar = _one("suspicious $5,000 transaction", ["31 CFR 1020.320"])
    assert "IS at least $5,000" in sar and "threshold IS met" in sar
    wire = _one("domestic wire of $3,000", ["31 CFR 1020.410"])
    assert "threshold IS met" in wire and "equal to $3,000" in wire
    assert "NOT met" in _one("domestic wire of $2,999", ["31 CFR 1020.410"])


def test_each_concept_computes_with_its_own_section():
    cases = [
        ("traveler carrying $12,000 in cash out of the united states", "31 CFR 1010.340", "IS met"),
        ("traveler carrying exactly $10,000 out of the united states", "31 CFR 1010.340", "NOT met"),
        ("foreign bank account holds $15,000 (FBAR)", "31 CFR 1010.306", "IS met"),
        ("a jeweler receives $11,500 in cash", "31 CFR 1010.330", "IS met"),
        ("a car dealer receives $10,000 in currency", "31 CFR 1010.330", "NOT met"),
        ("a $3,500 cashier's check bought with currency", "31 CFR 1010.415", "IS met"),
        ("travel rule for a $2,999 transmittal", "31 CFR 1010.410", "NOT met"),
    ]
    for q, sid, expect in cases:
        assert expect in _one(q, [sid]), q


def test_never_emitted_for_a_section_not_retrieved():
    assert threshold_facts("a $10,500 cash deposit, CTR?", ["31 CFR 1020.320"]) == []
    assert threshold_facts("a $10,500 cash deposit, CTR?", []) == []


def test_competing_concept_blocks_the_bank_ctr_fact():
    ids = ["31 CFR 1010.311", "31 CFR 1010.330"]
    out = threshold_facts("a car dealer receives $11,000 in cash", ids)
    assert len(out) == 1 and "1010.330" in out[0]
    out = threshold_facts("a bank customer deposits $11,000 in cash", ids)
    assert len(out) == 1 and "1010.311" in out[0]


def test_international_wire_excluded_from_domestic_funds_transfer_fact():
    assert threshold_facts("international wire of $5,000", ["31 CFR 1020.410"]) == []


def test_multiple_amounts_compared_individually_and_aggregated():
    out = _one("two cash deposits of $6,000 and $5,000 on the same business day", ["31 CFR 1010.311"])
    assert "$6,000 is less than" in out and "$5,000 is less than" in out
    assert "total is $11,000" in out and "$11,000 is greater than $10,000" in out
    out = _one("two cash deposits of $4,000 and $3,000 on the same day", ["31 CFR 1010.311"])
    assert "total is $7,000" in out and "$7,000 is less than" in out
    # no aggregate sentence when the query doesn't suggest aggregation
    assert "total is" not in _one("cash deposit of $11,000 vs earlier $2,000 deposit", ["31 CFR 1010.311"])


def test_no_amount_or_no_concept_gives_nothing():
    assert threshold_facts("how do I handle cash deposits", ["31 CFR 1010.311"]) == []
    assert threshold_facts("a $10,500 payment of HIPAA fines", ["31 CFR 1010.311"]) == []
    assert threshold_block("hello", []) == ""


def test_block_has_the_prefix_the_system_prompt_looks_for():
    b = threshold_block("A $10,500 cash deposit - CTR?", ["31 CFR 1010.311"])
    assert b.startswith("Computed amount check") and "- 31 CFR 1010.311" in b


def test_never_raises():
    assert threshold_facts(object(), None) == [] or isinstance(threshold_facts(object(), None), list)
    assert threshold_block(None, None) == ""


# --- multi-transaction awareness (GitHub issue #24) ---------------------------
ISSUE_Q = "So,a couple of transactions occured over 2 days.They were 4 transactions each of 5000 usd.What should I do?."
ALL_IDS = ["31 CFR 1020.320", "31 CFR 1010.313", "31 CFR 1010.314", "31 CFR 1010.311"]


def test_usd_amounts_extracted():
    assert extract_amounts("each of 5000 usd") == [5000.0]
    assert extract_amounts("paid USD 7,500 today") == [7500.0]
    assert extract_amounts("9,500 usd and $200") == [9500.0, 200.0]


@pytest.mark.parametrize("q,expected", [
    (ISSUE_Q, [5000.0] * 4),
    ("3 night-drop deposits of $4,000 each", [4000.0] * 3),
    ("2 withdrawals, $6,000 and $5,500, on the same day", [6000.0, 5500.0]),
    ("a client keeps wiring in 6,000 dollars", [6000.0]),
    ("what records must a bank keep for transfers of $3,000 or more?", []),  # "keep" is not "keeps"
    ("a single $9,000 deposit", []),
    ("1 deposit of $9,000", []),
    ("what is the CTR threshold, I have $12,000 and $3,000", []),
    ("4 transactions", []),
    ("", []),
    (None, []),
])
def test_multi_amounts(q, expected):
    assert multi_amounts(q) == expected


def test_note_computes_total_and_only_cites_retrieved_sections():
    note = multi_txn_note([5000.0] * 4, ALL_IDS)
    assert "total $20,000" in note and "$5,000 is less than $10,000" in note
    assert "ONE business day" in note and "$20,000 is greater than $10,000" in note
    assert "1010.314" in note and "structuring" in note.lower() and "1020.320(e)" in note
    assert "1010.314" not in multi_txn_note([5000.0] * 4, ["31 CFR 1020.320"])
    assert "1010.313" not in multi_txn_note([5000.0] * 4, ["31 CFR 1020.320"])
    assert "1020.314" in multi_txn_note([5000.0] * 4, ["31 CFR 1020.314"])
    assert multi_txn_note([5000.0] * 4, []) == "These 4 transactions total $20,000 (computed in code)."
    assert threshold_block("keeps wiring 6,000 dollars", []) == ""


def test_note_for_unstated_count_makes_no_total():
    note = multi_txn_note([6000.0], ALL_IDS)
    assert "total" not in note.split("1010.313")[0] and "then $" not in note


def test_note_is_part_of_threshold_block_for_multi_txn_only():
    assert "$20,000" in threshold_block(ISSUE_Q, ALL_IDS)
    assert "ONE business day" not in threshold_block("a $10,500 cash deposit, CTR?", ALL_IDS)


def test_quoted_rule_text_still_in_kb():
    assert "any one business day" in KB_TEXT["31 CFR 1010.313"]
    assert "Structure" in KB_TEXT["31 CFR 1010.314"]


def _state(q):
    return {"query": q, "trace": [], "intent": {"intent": "sar_filing", "description": "SAR", "confidence": 0.5, "has_signal": True}}


def test_planner_adds_extra_query_and_slots_only_for_multi_txn():
    plan = planner_node(_state(ISSUE_Q))["plan"]
    assert plan["top_k"] == 5 and plan["extra_query"] and "single transaction" in plan["retrieval_query"]
    plain = planner_node(_state("what is the SAR filing deadline"))["plan"]
    assert plain["top_k"] == 3 and plain["extra_query"] == ""


class _Ret:
    def __init__(self):
        self.queries = []

    def search(self, query, top_k=3, **_bias):
        self.queries.append(query)
        src, score = (("31 CFR 1010.314", 0.7) if query.startswith("structure") else
                      ("31 CFR 1010.313", 0.75) if "single transaction" in query else ("31 CFR 1020.320", 0.6))
        return [{"source_id": src, "title": "t", "text": "x", "score": score}]


def test_retriever_node_runs_extra_query_and_merges():
    state = _state(ISSUE_Q)
    state["plan"] = planner_node(state)["plan"]
    r = _Ret()
    ids = [h["source_id"] for h in retriever_node(state, retriever=r)["evidence"]]
    assert ids == ["31 CFR 1010.313", "31 CFR 1010.314", "31 CFR 1020.320"]
    assert len(r.queries) == 3  # raw + padded + structuring
    # unpadded plan (no intent signal) + extra still searches raw once plus the extra
    state["plan"] = {"retrieval_query": state["query"], "top_k": 5, "extra_query": "structure x"}
    r = _Ret()
    retriever_node(state, retriever=r)
    assert r.queries == [ISSUE_Q, "structure x"]


# --- GitHub #36: structuring cue, filing deadlines -----------------------------

from threshold_facts import DEADLINE_FACTS, deadline_facts, structuring_cue, structuring_note


@pytest.mark.parametrize("q,expected", [
    ("what if he deliberately splits it up over a few days to dodge that? whats that called and is it illegal", True),
    ("A customer keeps depositing just under 10,000 in cash", True),
    ("is structuring illegal", True),
    ("how can a customer avoid a CTR being filed", True),
    ("what is the SAR deadline", False),
    ("what is the CTR threshold for a cash deposit", False),
    ("", False),
])
def test_structuring_cue(q, expected):
    assert structuring_cue(q) is expected


@pytest.mark.parametrize("fact", DEADLINE_FACTS, ids=lambda f: f.concept)
def test_deadline_quote_is_verbatim_in_the_kb(fact):
    assert fact.quote in KB_TEXT[fact.section]


def test_sar_deadline_stated_only_when_section_retrieved():
    out = deadline_facts("what's the SAR deadline", ["31 CFR 1020.320", "31 CFR 1010.306"])
    assert len(out) == 1 and "30 calendar days" in out[0]
    assert deadline_facts("what's the SAR deadline", ["31 CFR 1010.306"]) == []
    assert deadline_facts("what is the CTR threshold", ["31 CFR 1020.320"]) == []
    assert "15 days" in deadline_facts("how many days do we have to file a CTR", ["31 CFR 1010.306"])[0]


def test_deadline_fact_is_in_the_block_without_any_dollar_amount():
    block = threshold_block("what's the SAR deadline", ["31 CFR 1020.320"])
    assert block.startswith("Computed amount check") and "30 calendar days" in block


def test_structuring_note_needs_cue_and_section():
    q = "he splits cash deposits over a few days to dodge reporting, is it illegal"
    assert "31 CFR 1010.314" in structuring_note(q, ["31 CFR 1010.314"])
    assert structuring_note(q, ["31 CFR 1010.311"]) == ""
    assert structuring_note("what is a SAR", ["31 CFR 1010.314"]) == ""
    assert "1010.314" in threshold_block(q, ["31 CFR 1010.314"])


def test_new_helpers_never_raise():
    for bad in (None, 5, object()):
        assert structuring_cue(bad) is False
        assert deadline_facts(bad, None) == []
        assert structuring_note(bad, None) == ""


def test_planner_adds_structuring_extra_query_for_a_vague_structuring_question():
    st = _state("what if he deliberately splits it up over a few days to dodge that? whats that called and is it illegal")
    plan = planner_node(st)["plan"]
    assert plan["extra_query"].startswith("structure") and plan["top_k"] == 5
    assert plan["retrieval_query"] == st["query"] + " SAR"  # main query is not padded with the aggregation text


_PROSE_DAYS = [
    "A customer deposited $9,000 Monday, $9,500 Tuesday, $9,000 Wednesday in cash at separate days, is that a problem",
    "he put in $9,000 on Monday and then $9,500 on Tuesday, what do we do",
    "our member made cash deposits of about $9k on separate days this week, is it reportable",
]


@pytest.mark.parametrize("q", _PROSE_DAYS)
def test_prose_multi_day_amounts_fire_cue_hint_and_extra_query(q):
    from agents import planner_node
    from threshold_facts import multi_amounts

    assert structuring_cue(q) or multi_amounts(q)  # structuring note and/or aggregation path
    plan = planner_node(_state(q))["plan"]
    assert plan["extra_query"].startswith("structure") and plan["top_k"] >= 5


def test_prose_multi_day_amounts_are_summed_in_code():
    from threshold_facts import multi_amounts

    assert multi_amounts(_PROSE_DAYS[0]) == [9000, 9500, 9000]


def test_single_amount_without_day_cue_is_not_multi():
    from threshold_facts import multi_amounts

    assert multi_amounts("what is the CTR threshold for a $10,000 deposit") == []


# --- GitHub #40: stated threshold without an amount; HIPAA breach deadlines ---------------------------------

from threshold_facts import BREACH_FACTS, breach_size_note


def test_threshold_question_without_amount_states_the_sections_own_threshold():
    out = threshold_facts("what is the CTR threshold for cash", ["31 CFR 1010.311"])
    assert len(out) == 1 and "more than $10,000" in out[0]
    sar = threshold_facts("Is there a dollar floor for a bank SAR?", ["31 CFR 1020.320"])
    assert len(sar) == 1 and "$5,000" in sar[0] and "do not say the rule has no dollar amount" in sar[0]
    assert threshold_facts("Is there a dollar floor for a bank SAR?", ["31 CFR 1010.311"]) == []  # section not retrieved


@pytest.mark.parametrize("fact", BREACH_FACTS, ids=lambda f: f.concept)
def test_breach_quote_is_verbatim_in_the_kb(fact):
    assert fact.quote in KB_TEXT[fact.section]


_BREACH_IDS = ["45 CFR 164.404", "45 CFR 164.406", "45 CFR 164.408", "45 CFR 164.410"]


def test_breach_deadline_states_the_60_day_outer_limit():
    out = " ".join(deadline_facts("HIPAA: if breach affect 600 patients, in how many days must we notify them and the HHS?", _BREACH_IDS))
    assert "no case later than 60 calendar days" in out and "45 CFR 164.404(b)" in out
    assert "164.408(b)" in out
    assert "600 is 500 or more individuals" in out  # head-count compared in code (breach_size_note)


def test_breach_size_is_compared_in_code():
    assert "fewer than 500" in breach_size_note("breach of 120 patients, when does HHS get told", _BREACH_IDS)
    assert "500 or more" in breach_size_note("a breach affecting 1,200 patients: when is HHS notified", _BREACH_IDS)
    assert breach_size_note("breach of 120 patients", ["45 CFR 164.404"]) == ""  # 164.408 not retrieved
    assert breach_size_note("when is HHS told about a breach", _BREACH_IDS) == ""  # no head-count


def test_breach_facts_need_breach_cue_and_retrieved_section():
    assert deadline_facts("how long to notify patients", _BREACH_IDS) == []  # no 'breach'
    assert deadline_facts("breach notification deadline", ["31 CFR 1020.320"]) == []
    assert deadline_facts("what is a breach", ["45 CFR 164.404"]) == []  # no timing/notify cue


def test_business_associate_question_gets_the_ba_rule_not_the_covered_entity_one():
    out = deadline_facts("how soon must a business associate tell the covered entity about a breach", _BREACH_IDS)
    assert len(out) == 1 and "164.410(b)" in out[0]


def test_media_notice_only_when_media_or_state_is_asked():
    q = "breach of unsecured PHI affecting 800 people in one state, what are the notification timelines"
    assert any("164.406" in f for f in deadline_facts(q, _BREACH_IDS))
    assert not any("164.406" in f for f in deadline_facts("breach affecting 20 patients, how many days to notify", _BREACH_IDS))


# --- GitHub #40: SAR compares the aggregate; spelled-out counts; contradiction check ----------------------

from threshold_facts import contradiction_notes


def test_spelled_out_transaction_count_is_aggregated():
    assert multi_amounts("three cash deposits of $4,000 each over two days") == [4000.0] * 3
    assert multi_amounts("one deposit of $4,000") == []


def test_sar_fact_compares_the_aggregate_not_each_deposit():
    out = threshold_facts("three cash deposits of $4,000 each, SAR minimum?", ["31 CFR 1020.320"])
    assert len(out) == 1 and "$12,000 is greater than $5,000" in out[0] and "$4,000 is less than" not in out[0]
    # a single deposit is still compared on its own
    assert "$4,000 is less than $5,000" in threshold_facts("a $4,000 deposit, SAR?", ["31 CFR 1020.320"])[0]


_SAR_Q = "three cash deposits of $4,000 each over two days. SAR minimum amount?"


@pytest.mark.parametrize("answer", [
    "The $12,000 total falls short of the $5,000 minimum for a SAR.",
    "There is no specific dollar amount threshold to file a SAR.",
    "The $5,000 threshold isn't a real filing requirement; file regardless of the amount.",
])
def test_contradiction_note_corrects_a_wrong_sar_threshold_claim(answer):
    notes = contradiction_notes(answer, _SAR_Q, ["31 CFR 1020.320"])
    assert len(notes) == 1 and "Correction" in notes[0] and "$5,000" in notes[0] and "IS met" in notes[0]


@pytest.mark.parametrize("answer", [
    "The deposits total $12,000, above the $5,000 SAR minimum, so file within 30 days.",
    "A SAR is filed on suspicion; the $5,000 minimum is exceeded here.",
    "",
])
def test_no_correction_when_the_answer_agrees(answer):
    assert contradiction_notes(answer, _SAR_Q, ["31 CFR 1020.320"]) == []


def test_contradiction_note_needs_the_section_retrieved_and_never_raises():
    assert contradiction_notes("no specific dollar amount threshold", _SAR_Q, ["31 CFR 1010.311"]) == []
    assert contradiction_notes(None, None, None) == []
    # a stated threshold with no amount in the query: "no dollar threshold" is still wrong
    assert contradiction_notes("there is no dollar threshold for a SAR", "what is the SAR dollar minimum", ["31 CFR 1020.320"])


from threshold_facts import missing_deadline_notes


def test_missing_deadline_is_appended_only_when_the_answer_omits_the_figure():
    q = "deposits of $9,500, do we need a SAR and how many days to file"
    ids = ["31 CFR 1020.320"]
    notes = missing_deadline_notes("Yes, file a SAR; the total exceeds $5,000.", q, ids)
    assert len(notes) == 1 and "30 calendar days" in notes[0] and "31 CFR 1020.320" in notes[0]
    assert missing_deadline_notes("File within 30 days of detection.", q, ids) == []
    assert missing_deadline_notes("anything", q, ["31 CFR 1010.311"]) == []  # section not retrieved
    assert missing_deadline_notes("anything", "what is the SAR threshold", ids) == []  # not a deadline question


def test_missing_breach_deadline_is_appended_for_the_hipaa_60_day_rule():
    q = "HIPAA: breach affects 600 patients, in how many days must we notify them and the HHS?"
    notes = missing_deadline_notes("You must notify immediately.", q, _BREACH_IDS)
    assert any("60 calendar days" in n and "164.404(b)" in n for n in notes)
    assert missing_deadline_notes("Within 60 days of discovery; HHS is told at the same time.", q, _BREACH_IDS) == []
    assert missing_deadline_notes(None, None, None) == []
