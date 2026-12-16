"""GitHub #125: a patient-records timing question ("how long do they have to give it to us and can they charge")
adds a standalone search for 45 CFR 164.524(b)(2)'s 30-day rule. Free: no AWS, no network."""
import pytest

from threshold_facts import HIPAA_ACCESS_TIMING_QUERY as Q
from threshold_facts import hipaa_access_timing_query as f

ASKS = [
    "How long does a covered entity have to give a patient a copy of their online chart, and can they charge a fee?",
    "how soon must we hand over a member's PHI copy when they request it, and can we bill them",
    "what's the deadline to respond to an individual's request for access to their electronic health record",
]


@pytest.mark.parametrize("q", ASKS)
def test_access_timing_question_adds_the_search(q):
    assert f(q, None, "deadline") == Q


def test_schema_deadline_kind_settles_timing_without_a_timing_word():
    assert f("a patient's request for a copy of their chart, what must the clinic do", None, "deadline") == Q


@pytest.mark.parametrize("q,fk", [
    ("how long do we keep a patient's records", "retention"),
    ("how many days to notify patients after a breach of their records", "deadline"),
    ("how long do we have to file a CTR for cash", "deadline"),
    ("what is the HIPAA minimum necessary standard for patient records", None),
    ("what fees may a clinic charge", None),
    ("how long must we retain patient records", None),
])
def test_other_questions_are_untouched(q, fk):
    assert f(q, None, fk) == ""


@pytest.mark.parametrize("bad", [None, 5, {}])
def test_never_raises(bad):
    assert f(bad, bad, bad) == ""
