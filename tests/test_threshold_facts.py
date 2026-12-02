"""threshold_facts.py - code-computed amount-vs-threshold facts. Free, no LLM."""
import json
import re
from pathlib import Path

import pytest

from threshold_facts import THRESHOLD_FACTS, extract_amounts, meets, threshold_block, threshold_facts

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
    assert threshold_facts("what is the CTR threshold for cash", ["31 CFR 1010.311"]) == []
    assert threshold_facts("a $10,500 payment of HIPAA fines", ["31 CFR 1010.311"]) == []
    assert threshold_block("hello", []) == ""


def test_block_has_the_prefix_the_system_prompt_looks_for():
    b = threshold_block("A $10,500 cash deposit - CTR?", ["31 CFR 1010.311"])
    assert b.startswith("Computed amount check") and "- 31 CFR 1010.311" in b


def test_never_raises():
    assert threshold_facts(object(), None) == [] or isinstance(threshold_facts(object(), None), list)
    assert threshold_block(None, None) == ""
