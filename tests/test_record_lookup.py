"""Issues #49, #52, #59: record numbers, counts, "most recent N", named
identifiers and "Showing N of M" are decided in code for the Case, Notification
and Document agents. Owns src/record_query.py plus the cross-agent regressions
(fake .chat() LLM, real stores on tmp_path, no network)."""
import json

import pytest

from case_agent import CaseAgentGraph
from case_store import CaseStore
from document_agent import DocumentAgentGraph
from document_store import DocumentStore
from groq_llm import GroqUnavailable
from notification_agent import NotificationAgentGraph
from notification_store import NotificationStore
from record_query import (
    CASE_NOUN,
    DOCUMENT_NOUN,
    NOTIFICATION_NOUN,
    count_answer,
    identifier_token,
    lookup_id,
    named_ids,
    recent_limit,
    truncation_notice,
    wants_count,
)


class _Scripted:
    """Replies in order; records every call."""

    model_id = "fake-test-model"

    def __init__(self, *replies):
        self.replies = list(replies)
        self.calls = []

    def chat(self, system_prompt, user_message):
        self.calls.append(user_message)
        return self.replies[len(self.calls) - 1] if len(self.calls) <= len(self.replies) else "fake synthesized answer"


class _Down:
    model_id = "fake-test-model"

    def __init__(self):
        self.calls = 0

    def chat(self, system_prompt, user_message):
        self.calls += 1
        raise GroqUnavailable("simulated outage")


class _ParseThenDown:
    """Parses fine, then the synthesis call fails (forces the template answer)."""

    model_id = "fake-test-model"

    def __init__(self, parse_reply):
        self.parse_reply = parse_reply
        self.n = 0

    def chat(self, system_prompt, user_message):
        self.n += 1
        if self.n == 1:
            return self.parse_reply
        raise GroqUnavailable("simulated outage")


@pytest.fixture(autouse=True)
def _no_real_case_store(tmp_path, monkeypatch):
    import document_agent
    import notification_agent

    for mod in (notification_agent, document_agent):
        monkeypatch.setattr(mod, "DEFAULT_CASE_STORE_PATH", tmp_path / "no_such_dir" / "cases.json")


# --- helper ------------------------------------------------------------------


@pytest.mark.parametrize(
    "text,noun,expected",
    [
        ("Show me case 11", CASE_NOUN, 11),
        ("show me case 10 with its priority and status", CASE_NOUN, 10),
        ("Show notification 26 with its severity", NOTIFICATION_NOUN, 26),
        ("Show me document 9", DOCUMENT_NOUN, 9),
        ("what's the status of document 1", DOCUMENT_NOUN, 1),
        ("case #7", CASE_NOUN, 7),
        ("escalate case 3", CASE_NOUN, None),  # a write, not a lookup
        ("show me case 3 and case 4", CASE_NOUN, None),
        ("open case 11", CASE_NOUN, None),
        ("notify the CCO about TEST-ACCT-9998", CASE_NOUN, None),
    ],
)
def test_lookup_id(text, noun, expected):
    assert lookup_id(text, noun) == expected


def test_named_ids_only_counts_numbers_after_the_noun():
    assert named_ids("notify about case 3 and TEST-ACCT-9998", CASE_NOUN) == [3]


@pytest.mark.parametrize("text,expected", [
    ("How many cases do we have in total?", True),
    ("what is the total number of notifications", True),
    ("list every case", False),
    ("close case 3, how many are left", False),  # contains a write word
])
def test_wants_count(text, expected):
    assert wants_count(text) is expected


@pytest.mark.parametrize("text,expected", [
    ("Show me the 3 most recent cases", 3),
    ("the last five notifications", 5),
    ("latest 2 documents", 2),
    ("list all cases", None),
])
def test_recent_limit(text, expected):
    assert recent_limit(text) == expected


@pytest.mark.parametrize("text,expected", [
    ("list all cases for TEST-ACCT-9999", "TEST-ACCT-9999"),
    ("show document NONEXISTENT-ZZZ", "NONEXISTENT-ZZZ"),
    ("cases for account 5521", "5521"),
    ("sign-off status of the e-records", None),
    ("list all cases", None),
])
def test_identifier_token(text, expected):
    assert identifier_token(text) == expected


def test_notice_and_count_wording():
    assert truncation_notice({"items": [1, 2], "total": 5}, "items", "things", "narrow it").startswith("(Showing 2 of 5")
    assert "3 most recent of 11" in truncation_notice(
        {"items": [1, 2, 3], "total": 11, "requested_limit": 3}, "items", "things", "x"
    )
    assert truncation_notice({"items": [1], "total": 1}, "items", "things", "x") == ""
    assert count_answer("cases", 1).startswith("There is 1 case")


# --- Case agent --------------------------------------------------------------


def _case_parse(intent, **fields):
    base = {"intent": intent, "case_id": None, "title": "", "description": "", "domain": "", "priority": "",
            "status": "", "note": "", "query": ""}
    base.update(fields)
    return json.dumps(base)


@pytest.fixture
def cases(tmp_path):
    store = CaseStore(tmp_path / "cases.json")
    for i in range(1, 12):
        store.create_case(f"Case about acct {1000 + i}", "", "bsa_aml" if i % 2 else "other", "high" if i % 3 else "low")
    store.update_case(2, status="closed")
    return store


@pytest.mark.parametrize("text", ["Show me case 11", "show me case 10 with its priority and status"])
def test_case_lookup_by_number_is_read_in_code(cases, text):
    llm = _Scripted("here it is")
    r = CaseAgentGraph(llm=llm, case_store=cases).handle(text)
    assert len(llm.calls) == 1  # the synthesis call only; no parse call
    assert [c["id"] for c in r.result["cases"]] == [int(text.split("case ")[1].split()[0])]


def test_case_lookup_of_missing_number_says_not_found_without_the_model(cases):
    llm = _Scripted()
    r = CaseAgentGraph(llm=llm, case_store=cases).handle("Show me case 99")
    assert "couldn't find case #99" in r.answer and llm.calls == []


def test_case_count_is_computed_in_code_even_when_the_model_says_none(cases):
    llm = _Scripted(_case_parse("none"))
    r = CaseAgentGraph(llm=llm, case_store=cases).handle("How many cases do we have in total?")
    assert "There are 11 cases in total" in r.answer and len(llm.calls) == 1


def test_case_count_survives_a_model_outage(cases):
    r = CaseAgentGraph(llm=_Down(), case_store=cases).handle("How many cases are there?")
    assert "There are 11 cases" in r.answer


def test_case_list_every_case_is_not_narrowed_to_open(cases):
    llm = _Scripted(_case_parse("list", status="open"), "all of them")
    r = CaseAgentGraph(llm=llm, case_store=cases).handle("list every case")
    assert r.parsed["status"] is None and r.result["total"] == 11


def test_case_list_over_the_cap_says_showing_10_of_11_and_orders_newest_first(cases):
    r = CaseAgentGraph(llm=_ParseThenDown(_case_parse("list")), case_store=cases).handle("list all cases")
    assert "Showing 10 of 11 matching cases" in r.answer
    # Same-second timestamps: ties go to the higher id, so the oldest (#1) is the one cut, and the note says so.
    assert [c["id"] for c in r.result["cases"]] == list(range(11, 1, -1))


def test_case_most_recent_n_respects_the_limit(cases):
    llm = _Scripted(_case_parse("list"), "the latest")
    r = CaseAgentGraph(llm=llm, case_store=cases).handle("Show me the 3 most recent cases")
    assert len(r.result["cases"]) == 3 and r.result["total"] == 11
    assert "Showing the 3 most recent of 11" in r.answer


def test_case_domain_named_in_a_list_is_a_filter(cases):
    llm = _Scripted(_case_parse("list", status="open", priority="high"), "bsa ones")
    r = CaseAgentGraph(llm=llm, case_store=cases).handle("list the open high priority BSA cases")
    assert r.result["cases"] and all(c["domain"] == "bsa_aml" and c["priority"] == "high" for c in r.result["cases"])


def test_case_list_for_an_account_becomes_a_search_for_it(cases):
    llm = _Scripted(_case_parse("list"), "just that one")
    r = CaseAgentGraph(llm=llm, case_store=cases).handle("list all cases for acct 1005")
    assert [c["id"] for c in r.result["cases"]] == [5]


def test_case_unknown_account_is_not_found_not_every_case(cases):
    r = CaseAgentGraph(llm=_Scripted(_case_parse("list")), case_store=cases).handle("list all cases for TEST-ACCT-9999")
    assert "couldn't find a case matching 'TEST-ACCT-9999'" in r.answer


# --- Notification agent ------------------------------------------------------


def _notif_parse(intent, **fields):
    base = {"intent": intent, "notification_id": None, "subject": "", "body": "", "severity": "", "recipient": "",
            "case_id": None, "status": "", "query": ""}
    base.update(fields)
    return json.dumps(base)


@pytest.fixture
def notes(tmp_path):
    store = NotificationStore(tmp_path / "notifications.json")
    for i in range(1, 13):
        store.create_notification(f"Alert {i} about acct {2000 + i}", "", "low")
    store.acknowledge_notification(3)
    return store


def test_notification_lookup_by_number(notes):
    llm = _Scripted("found it")
    r = NotificationAgentGraph(llm=llm, notification_store=notes).handle("Show notification 7 with its severity")
    assert [n["id"] for n in r.result["notifications"]] == [7] and len(llm.calls) == 1


def test_notification_lookup_of_missing_number(notes):
    llm = _Scripted()
    r = NotificationAgentGraph(llm=llm, notification_store=notes).handle("Show notification 26")
    assert "couldn't find notification #26" in r.answer and llm.calls == []


def test_notification_count_in_code(notes):
    r = NotificationAgentGraph(llm=_Scripted(_notif_parse("none")), notification_store=notes).handle(
        "How many notifications do we have in total?"
    )
    assert "There are 12 notifications in total" in r.answer


def test_notification_showing_counts_match_the_filtered_list(notes):
    r = NotificationAgentGraph(llm=_ParseThenDown(_notif_parse("list")), notification_store=notes).handle(
        "list all notifications"
    )
    assert "Showing 10 of 12 matching notifications" in r.answer
    r = NotificationAgentGraph(llm=_Scripted(_notif_parse("list", status="sent"), "x"), notification_store=notes).handle(
        "list the unacknowledged notifications"
    )
    assert r.result["total"] == 11 and "Showing 10 of 11" in r.answer


def test_notification_most_recent_n(notes):
    llm = _Scripted(_notif_parse("list"), "latest")
    r = NotificationAgentGraph(llm=llm, notification_store=notes).handle("show the 3 most recent notifications")
    assert [n["id"] for n in r.result["notifications"]] == [12, 11, 10]


def test_account_name_is_not_read_as_a_case_id(notes, tmp_path):
    cases = CaseStore(tmp_path / "cases.json")
    llm = _Scripted(_notif_parse("send", subject="Review TEST-ACCT-9998", case_id=9998), "sent")
    r = NotificationAgentGraph(llm=llm, notification_store=notes, case_store=cases).handle(
        "notify the compliance manager about TEST-ACCT-9998"
    )
    assert "send_blocked" not in r.result
    assert r.result["sent_notification"]["case_id"] is None


def test_notification_unknown_identifier_is_not_found(notes):
    r = NotificationAgentGraph(llm=_Scripted(_notif_parse("list")), notification_store=notes).handle(
        "list notifications for TEST-ACCT-9999"
    )
    assert "couldn't find a notification matching 'TEST-ACCT-9999'" in r.answer


# --- Document agent ----------------------------------------------------------


def _doc_parse(intent, **fields):
    base = {"intent": intent, "document_id": None, "decision": "", "title": "", "doc_type": "", "notes": "",
            "reviewer": "", "case_id": None, "status": "", "query": ""}
    base.update(fields)
    return json.dumps(base)


@pytest.fixture
def docs(tmp_path):
    store = DocumentStore(tmp_path / "documents.json")
    for i in range(1, 12):
        store.submit_document(f"HIPAA access log batch {i}", "hipaa_access_log")
    return store


def test_document_lookup_by_number_never_parse_errors(docs):
    llm = _Scripted("here")
    r = DocumentAgentGraph(llm=llm, store=docs).handle("Show me document 9")
    assert [d["id"] for d in r.result["documents"]] == [9] and len(llm.calls) == 1


def test_document_lookup_of_missing_number(docs):
    llm = _Scripted()
    r = DocumentAgentGraph(llm=llm, store=docs).handle("Show me document 99")
    assert "couldn't find document #99" in r.answer and llm.calls == []


@pytest.mark.parametrize("parse", ["list", "search"])
def test_nonexistent_document_is_not_found_not_an_unrelated_one(docs, parse):
    llm = _Scripted(_doc_parse(parse, query="NONEXISTENT-ZZZ"))
    r = DocumentAgentGraph(llm=llm, store=docs).handle("show me document NONEXISTENT-ZZZ")
    assert "couldn't find a document matching 'NONEXISTENT-ZZZ'" in r.answer
    assert len(llm.calls) == 1  # parse only; fixed wording, no synthesis


def test_nonexistent_document_in_a_status_question_is_not_found(docs):
    llm = _Scripted(_doc_parse("none"))
    r = DocumentAgentGraph(llm=llm, store=docs).handle("what is the status of NONEXISTENT-ZZZ?")
    assert "couldn't find a document matching 'NONEXISTENT-ZZZ'" in r.answer


def test_document_list_over_the_cap_says_showing_10_of_11(docs):
    r = DocumentAgentGraph(llm=_ParseThenDown(_doc_parse("list")), store=docs).handle("list all documents")
    assert "Showing 10 of 11 matching documents" in r.answer
    assert [d["id"] for d in r.result["documents"]][0] == 11


def test_document_search_over_the_cap_is_not_silently_cut(docs):
    r = DocumentAgentGraph(llm=_Scripted(_doc_parse("search", query="access log"), "found"), store=docs).handle(
        "search documents for access log"
    )
    assert r.result["total"] == 11 and "Showing 10 of 11" in r.answer


def test_document_count_and_recent_limit(docs):
    r = DocumentAgentGraph(llm=_Scripted(_doc_parse("none")), store=docs).handle("How many documents are pending?")
    assert "There are 11 documents" in r.answer
    r = DocumentAgentGraph(llm=_Scripted(_doc_parse("list"), "x"), store=docs).handle("the 2 most recent documents")
    assert [d["id"] for d in r.result["documents"]] == [11, 10]


def test_document_account_name_is_not_a_case_id(docs):
    llm = _Scripted(_doc_parse("submit", title="Log for TEST-ACCT-9998", case_id=9998), "submitted")
    r = DocumentAgentGraph(llm=llm, store=docs).handle("submit the log for TEST-ACCT-9998 for review")
    assert "submit_blocked" not in r.result and r.result["submitted_document"]["case_id"] is None


def test_named_document_with_a_none_parse_is_still_a_not_found_lookup(docs):
    r = DocumentAgentGraph(llm=_Scripted(_doc_parse("none")), store=docs).handle("show me document NONEXISTENT-ZZZ")
    assert "couldn't find a document matching 'NONEXISTENT-ZZZ'" in r.answer
