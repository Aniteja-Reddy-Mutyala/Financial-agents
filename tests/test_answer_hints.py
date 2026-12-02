"""answer_hints.py - deterministic amount-vs-threshold facts and guarded
section clarifications, plus their wiring into summarizer_node. Free."""
import pytest

from answer_hints import answer_hints, domain_notes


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
    out = answer_hints("a $10,500 cash deposit, any subpoena?", "ctr_filing", ["31 CFR 1010.311"])
    assert out.startswith("Computed amount check")
    assert answer_hints("hello", "greeting", []) == ""
    assert answer_hints(object(), None, None) == "" or isinstance(answer_hints(object(), None, None), str)
