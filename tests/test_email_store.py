"""Unit tests for EmailStore's machinery (src/email_store.py) —
create/list/search, persistence, and edge cases — against a
tmp_path-based store file, never the real data/emails.json. See
write-compliance-tests for the three-tier coverage pattern this
follows.
"""
import pytest

from email_store import EmailStore, EmailStoreError


@pytest.fixture
def store(tmp_path):
    return EmailStore(tmp_path / "emails.json")


# --- Clear-cut ---------------------------------------------------------


def test_create_email_persists_and_is_listed(store):
    email = store.create_email("sent", "jane@example.com", "me@example.com", "Q3 numbers", "See attached.")

    assert email["to"] == "jane@example.com"
    assert email["from"] == "me@example.com"
    assert email["subject"] == "Q3 numbers"
    assert email["id"] == 1
    assert store.list_emails("sent") == [email]


def test_create_email_assigns_increasing_ids(store):
    first = store.create_email("sent", "a@example.com", "me@example.com", "One", "...")
    second = store.create_email("sent", "b@example.com", "me@example.com", "Two", "...")

    assert second["id"] == first["id"] + 1


def test_list_emails_sorted_most_recent_first(store):
    store.create_email("inbox", "me@example.com", "a@example.com", "Earlier", "...")
    store.create_email("inbox", "me@example.com", "b@example.com", "Later", "...")
    # Force a deterministic, non-ambiguous timestamp order rather than
    # relying on wall-clock timing between the two create_email() calls
    # above (which could tie within the same second).
    emails = store._read()
    emails[0]["timestamp"] = "2026-01-01T09:00:00"
    emails[1]["timestamp"] = "2026-01-01T10:00:00"
    store._write(emails)

    subjects = [e["subject"] for e in store.list_emails("inbox")]
    assert subjects == ["Later", "Earlier"]


def test_search_emails_matches_subject_case_insensitive(store):
    store.create_email("sent", "jane@example.com", "me@example.com", "Q3 Numbers", "body text")

    results = store.search_emails("q3")

    assert len(results) == 1


def test_search_emails_matches_body(store):
    store.create_email("sent", "jane@example.com", "me@example.com", "Update", "the budget forecast is attached")

    results = store.search_emails("budget")

    assert len(results) == 1


def test_search_emails_restricted_to_folder(store):
    store.create_email("sent", "jane@example.com", "me@example.com", "Q3 numbers", "...")
    store.create_email("inbox", "me@example.com", "jane@example.com", "Q3 numbers reply", "...")

    results = store.search_emails("q3", folder="sent")

    assert len(results) == 1
    assert results[0]["folder"] == "sent"


def test_persistence_across_instances(tmp_path):
    path = tmp_path / "emails.json"
    EmailStore(path).create_email("sent", "jane@example.com", "me@example.com", "Q3 numbers", "...")

    reopened = EmailStore(path)

    assert reopened.list_emails("sent")[0]["subject"] == "Q3 numbers"


# --- Edge cases ----------------------------------------------------------


def test_list_emails_empty_store_returns_empty_list(store):
    assert store.list_emails("inbox") == []


def test_create_email_rejects_missing_recipient(store):
    with pytest.raises(EmailStoreError):
        store.create_email("sent", "", "me@example.com", "Subject", "body")


def test_create_email_rejects_unknown_folder(store):
    with pytest.raises(EmailStoreError):
        store.create_email("drafts", "jane@example.com", "me@example.com", "Subject", "body")


def test_list_emails_rejects_unknown_folder(store):
    with pytest.raises(EmailStoreError):
        store.list_emails("drafts")


def test_search_emails_rejects_unknown_folder(store):
    with pytest.raises(EmailStoreError):
        store.search_emails("q3", folder="drafts")


def test_search_emails_empty_query_matches_nothing(store):
    store.create_email("sent", "jane@example.com", "me@example.com", "Q3 numbers", "...")

    assert store.search_emails("") == []
    assert store.search_emails("   ") == []


def test_search_emails_no_match_returns_empty_list(store):
    store.create_email("sent", "jane@example.com", "me@example.com", "Q3 numbers", "...")

    assert store.search_emails("nonexistent") == []


def test_corrupted_store_file_raises_jsondecodeerror_on_read(tmp_path):
    # Documents the contract email_agent.py's nodes rely on to catch
    # and degrade from a corrupted store file (see its StoreUnavailable
    # tuple) rather than this surfacing as some other, unhandled shape.
    import json

    store_path = tmp_path / "emails.json"
    store_path.write_text("{not valid json!!!")
    store = EmailStore(store_path)

    with pytest.raises(json.JSONDecodeError):
        store.list_emails("inbox")


def test_search_by_party_and_direction(tmp_path):
    store = EmailStore(tmp_path / "e.json")
    store.create_email("sent", "sam@x.com", "me@example.com", "A", "a")
    store.create_email("inbox", "me@example.com", "sam@x.com", "B", "b")
    assert len(store.search_emails("", party="sam@x.com")) == 2
    assert [e["subject"] for e in store.search_emails("", party="sam@x.com", direction="to")] == ["A"]
    assert [e["subject"] for e in store.search_emails("", party="SAM@x.com", direction="from")] == ["B"]
    assert store.search_emails("", party="") == []


def test_same_second_emails_list_newest_first(tmp_path):
    # Timestamps have one-second resolution; the later id must come first (#30).
    store = EmailStore(tmp_path / "emails.json")
    store.create_email("sent", "jane@example.com", "me@example.com", "First", "a")
    store.create_email("sent", "jane@example.com", "me@example.com", "Second", "b")
    emails = store._read()
    for e in emails:
        e["timestamp"] = "2026-01-01T10:00:00"
    store._write(emails)

    assert [e["subject"] for e in store.list_emails("sent")] == ["Second", "First"]
    assert [e["subject"] for e in store.search_emails("", party="jane")] == ["Second", "First"]
