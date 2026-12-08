"""Unit tests for NotificationStore's machinery (src/notification_store.py)
— create/acknowledge/list/search, severity routing, persistence, and edge
cases — against a tmp_path-based store file, never the real
data/notifications.json. See write-compliance-tests for the three-tier
coverage pattern.
"""
import json

import pytest

from notification_store import (
    SEVERITY_ROUTING,
    NotificationStore,
    NotificationStoreError,
    normalize_recipient,
)


@pytest.fixture
def store(tmp_path):
    return NotificationStore(tmp_path / "notifications.json")


# --- Clear-cut ---------------------------------------------------------


def test_create_notification_persists_with_defaults(store):
    n = store.create_notification("Structuring on acct 1234", "deposits under $10k", "high", case_id=3)

    assert n["id"] == 1
    assert n["status"] == "sent"
    assert n["severity"] == "high"
    assert n["case_id"] == 3
    assert n["acknowledged_at"] is None
    assert store.get_notification(1) == n


def test_create_notification_assigns_increasing_ids(store):
    first = store.create_notification("One")
    second = store.create_notification("Two")

    assert second["id"] == first["id"] + 1


@pytest.mark.parametrize("severity", ["low", "medium", "high"])
def test_unnamed_recipient_is_routed_by_severity(store, severity):
    n = store.create_notification("Flagged item", severity=severity)

    assert n["recipient"] == SEVERITY_ROUTING[severity]


def test_explicit_recipient_overrides_severity_routing(store):
    n = store.create_notification("Flagged item", severity="low", recipient="Chief Compliance Officer")

    assert n["recipient"] == "Chief Compliance Officer"


def test_acknowledge_marks_notification_and_persists(store):
    n = store.create_notification("Flagged item")

    acked = store.acknowledge_notification(n["id"])

    assert acked["status"] == "acknowledged"
    assert acked["acknowledged_at"] is not None
    assert store.get_notification(n["id"])["status"] == "acknowledged"


def test_acknowledge_is_idempotent_and_keeps_first_timestamp(store, monkeypatch):
    import notification_store

    n = store.create_notification("Flagged item")
    monkeypatch.setattr(notification_store, "_now", lambda: "2026-01-01T00:00:00")
    first = store.acknowledge_notification(n["id"])
    monkeypatch.setattr(notification_store, "_now", lambda: "2026-02-02T00:00:00")
    second = store.acknowledge_notification(n["id"])

    assert first["acknowledged_at"] == second["acknowledged_at"] == "2026-01-01T00:00:00"


def test_list_filters_by_status_and_recipient(store):
    a = store.create_notification("A", severity="high")
    store.create_notification("B", severity="low")
    store.acknowledge_notification(a["id"])

    assert [n["subject"] for n in store.list_notifications(status="sent")] == ["B"]
    assert [n["subject"] for n in store.list_notifications(recipient="Chief Compliance Officer")] == ["A"]
    assert store.list_notifications(status="acknowledged", recipient="Compliance Analyst") == []


def test_list_is_newest_first_and_honors_limit(store):
    for i in range(5):
        store.create_notification(f"N{i}")

    listed = store.list_notifications(limit=2)

    assert [n["subject"] for n in listed] == ["N4", "N3"]


def test_search_matches_subject_and_body_case_insensitively(store):
    store.create_notification("Structuring pattern", "acct 1234")
    store.create_notification("Unrelated", "mentions STRUCTURING in body")
    store.create_notification("Other")

    found = store.search_notifications("structuring")

    assert {n["subject"] for n in found} == {"Structuring pattern", "Unrelated"}


def test_search_respects_status_and_recipient_filters(store):
    a = store.create_notification("Structuring A", severity="high")
    store.create_notification("Structuring B", severity="low")
    store.acknowledge_notification(a["id"])

    assert [n["subject"] for n in store.search_notifications("structuring", status="sent")] == ["Structuring B"]
    assert [n["subject"] for n in store.search_notifications("structuring", recipient="Compliance Analyst")] == [
        "Structuring B"
    ]


# --- Persistence --------------------------------------------------------


def test_notifications_persist_across_store_instances(tmp_path):
    path = tmp_path / "notifications.json"
    NotificationStore(path).create_notification("Persisted")

    assert NotificationStore(path).list_notifications()[0]["subject"] == "Persisted"


def test_new_store_creates_empty_file(tmp_path):
    path = tmp_path / "nested" / "notifications.json"

    NotificationStore(path)

    assert json.loads(path.read_text()) == []


# --- Normalization -------------------------------------------------------


@pytest.mark.parametrize(
    "name, expected",
    [
        ("chief compliance officer", "Chief Compliance Officer"),
        ("  Compliance Manager ", "Compliance Manager"),
        ("COMPLIANCE ANALYST", "Compliance Analyst"),
        ("the CEO", None),
        ("", None),
        (None, None),
    ],
)
def test_normalize_recipient(name, expected):
    assert normalize_recipient(name) == expected


# --- Malformed requests --------------------------------------------------


@pytest.mark.parametrize("subject", ["", "   ", None])
def test_create_rejects_empty_subject(store, subject):
    with pytest.raises(NotificationStoreError):
        store.create_notification(subject)


def test_create_rejects_unknown_severity_and_recipient(store):
    with pytest.raises(NotificationStoreError):
        store.create_notification("A", severity="urgent")
    with pytest.raises(NotificationStoreError):
        store.create_notification("A", recipient="Some Random Person")
    assert store.list_notifications() == []  # nothing half-written


def test_unknown_id_raises(store):
    with pytest.raises(NotificationStoreError):
        store.get_notification(99)
    with pytest.raises(NotificationStoreError):
        store.acknowledge_notification(99)


def test_list_and_search_reject_unknown_filters(store):
    with pytest.raises(NotificationStoreError):
        store.list_notifications(status="archived")
    with pytest.raises(NotificationStoreError):
        store.list_notifications(recipient="Nobody")
    with pytest.raises(NotificationStoreError):
        store.search_notifications("a", status="archived")
    with pytest.raises(NotificationStoreError):
        store.search_notifications("a", recipient="Nobody")


def test_list_and_search_filter_by_severity(store):
    store.create_notification("Alpha low", severity="low")
    store.create_notification("Alpha high", severity="high")
    store.create_notification("Beta low", severity="low")

    assert [n["subject"] for n in store.list_notifications(severity="low")] == ["Beta low", "Alpha low"]
    assert [n["subject"] for n in store.search_notifications("alpha", severity="high")] == ["Alpha high"]
    assert store.list_notifications(severity="medium") == []


def test_list_and_search_reject_unknown_severity(store):
    with pytest.raises(NotificationStoreError):
        store.list_notifications(severity="urgent")
    with pytest.raises(NotificationStoreError):
        store.search_notifications("a", severity="urgent")


# --- Edge cases ----------------------------------------------------------


@pytest.mark.parametrize("query", ["", "   ", "\n"])
def test_empty_search_query_matches_nothing(store, query):
    store.create_notification("Something")

    assert store.search_notifications(query) == []


def test_list_on_empty_store_is_empty(store):
    assert store.list_notifications() == []


def test_unicode_and_long_input_round_trip(store):
    subject = "Überweisung — 疑わしい取引 " + "x" * 5000
    n = store.create_notification(subject, "néant")

    assert store.get_notification(n["id"])["subject"] == subject.strip()


def test_recipient_default_severity_is_inverse_of_routing():
    from notification_store import RECIPIENT_DEFAULT_SEVERITY, SEVERITY_ROUTING

    assert RECIPIENT_DEFAULT_SEVERITY == {
        "Compliance Analyst": "low",
        "Compliance Manager": "medium",
        "Chief Compliance Officer": "high",
    }
    for severity, recipient in SEVERITY_ROUTING.items():
        assert RECIPIENT_DEFAULT_SEVERITY[recipient] == severity
