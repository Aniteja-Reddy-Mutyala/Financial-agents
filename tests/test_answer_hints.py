"""answer_hints.py - deterministic amount-vs-threshold facts and guarded
section clarifications, plus their wiring into summarizer_node. Free."""
import pytest

from answer_hints import amount_fact, answer_hints, domain_notes, extract_amounts


@pytest.mark.parametrize(
    "q,expected",
    [
        ("a $10,500 cash deposit", [10500.0]),
        ("$10,000.01 and $5k", [10000.01, 5000.0]),
        ("2 million dollars moved", [2_000_000.0]),
        ("12,000 dollars", [12000.0]),
        ("no money here", []),
        ("", []),
        (None, []),
    ],
)
def test_extract_amounts(q, expected):
    assert extract_amounts(q) == expected


def test_ctr_over_threshold():
    f = amount_fact("A customer made a $10,500 cash deposit - CTR?", "ctr_filing")
    assert "$10,500 is MORE than $10,000" in f and "1010.311" in f


def test_ctr_exactly_at_threshold_is_not_over():
    f = amount_fact("Does a $10,000 money order trigger a CTR?", "ctr_filing")
    assert "NOT more than" in f and "NOT exceeded" in f


def test_ctr_under_threshold():
    assert "LESS than $10,000" in amount_fact("a $9,000 deposit", "ctr_filing")


def test_sar_threshold_is_at_least():
    assert "MORE than $5,000" in amount_fact("a $6,000 transaction", "sar_filing")
    assert "meets it" in amount_fact("a $5,000 transaction", "sar_filing")


def test_domestic_wire_recordkeeping_uses_3000():
    f = amount_fact("records for a domestic wire transfer of $5,000", "recordkeeping")
    assert "$3,000" in f and "MORE than $3,000" in f and "1020.410" in f


def test_international_or_non_wire_recordkeeping_has_no_fact():
    assert amount_fact("international wire transfer of $5,000", "recordkeeping") is None
    assert amount_fact("keep records of a $5,000 loan", "recordkeeping") is None


def test_no_fact_without_amount_or_known_intent():
    assert amount_fact("what is the CTR threshold", "ctr_filing") is None
    assert amount_fact("a $10,500 thing", "hipaa_privacy_security") is None


def test_sar_confidentiality_note_requires_the_section_in_evidence():
    q = "Is there a safe harbor for sharing SAR information with a correspondent bank?"
    assert domain_notes(q, ["31 CFR 1010.540"]) == []
    notes = domain_notes(q, ["31 CFR 1010.540", "31 CFR 1020.320"])
    assert len(notes) == 1 and "1020.320(e)" in notes[0] and "confidential" in notes[0]


def test_cdd_program_note():
    q = "minimum requirements for an AML program's customer due diligence procedures at a bank"
    assert "1020.210(a)(2)(v)" in domain_notes(q, ["31 CFR 1020.210"])[0]
    assert domain_notes(q, ["31 CFR 1010.620"]) == []


def test_subpoena_note():
    q = "Does HIPAA require notification when PHI is disclosed in response to a subpoena?"
    note = domain_notes(q, ["45 CFR 164.512"])[0]
    assert "164.512(e)" in note and "satisfactory assurance" in note
    assert domain_notes(q, ["45 CFR 164.520"]) == []
    assert domain_notes("what is a notice of privacy practices", ["45 CFR 164.512"]) == []


def test_answer_hints_joins_and_never_raises():
    out = answer_hints("a $10,500 deposit, any subpoena?", "ctr_filing", ["31 CFR 1010.311"])
    assert out.startswith("Computed amount check")
    assert answer_hints("hello", "greeting", []) == ""
    assert answer_hints(object(), None, None) == "" or isinstance(answer_hints(object(), None, None), str)
