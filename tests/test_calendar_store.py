"""Unit tests for CalendarStore's machinery (src/calendar_store.py) —
list/find_conflict/suggest_slots/create_event, persistence, and edge
cases — against a tmp_path-based store file, never the real
data/calendar_events.json. See write-compliance-tests for the
three-tier coverage pattern this follows.
"""
import pytest

from calendar_store import CalendarStore, CalendarStoreError


@pytest.fixture
def store(tmp_path):
    return CalendarStore(tmp_path / "events.json")


# --- Clear-cut ---------------------------------------------------------


def test_create_event_persists_and_is_listed(store):
    event = store.create_event("2026-12-01", "10:00", "10:30", "Standup", ["a@example.com"])

    assert event == {
        "date": "2026-12-01",
        "start_time": "10:00",
        "end_time": "10:30",
        "title": "Standup",
        "attendees": ["a@example.com"],
    }
    assert store.list_events("2026-12-01") == [event]


def test_list_events_sorted_by_start_time(store):
    store.create_event("2026-12-01", "14:00", "14:30", "Later")
    store.create_event("2026-12-01", "09:00", "09:30", "Earlier")

    titles = [e["title"] for e in store.list_events("2026-12-01")]
    assert titles == ["Earlier", "Later"]


def test_find_conflict_detects_overlap(store):
    store.create_event("2026-12-01", "10:00", "10:30", "Standup")

    conflict = store.find_conflict("2026-12-01", "10:15", "10:45")

    assert conflict["title"] == "Standup"


def test_find_conflict_none_when_free(store):
    store.create_event("2026-12-01", "10:00", "10:30", "Standup")

    assert store.find_conflict("2026-12-01", "11:00", "11:30") is None


def test_suggest_slots_skips_busy_time(store):
    store.create_event("2026-12-01", "09:00", "17:00", "All day block")

    assert store.suggest_slots("2026-12-01", 30) == []


def test_suggest_slots_finds_free_time(store):
    store.create_event("2026-12-01", "09:00", "10:00", "Morning sync")

    slots = store.suggest_slots("2026-12-01", 30, n=2)

    assert slots == ["10:00", "10:30"]


def test_persistence_across_instances(tmp_path):
    path = tmp_path / "events.json"
    CalendarStore(path).create_event("2026-12-01", "10:00", "10:30", "Standup")

    reopened = CalendarStore(path)

    assert reopened.list_events("2026-12-01")[0]["title"] == "Standup"


# --- Edge cases ----------------------------------------------------------


def test_list_events_empty_store_returns_empty_list(store):
    assert store.list_events("2026-12-01") == []


def test_find_conflict_empty_store_returns_none(store):
    assert store.find_conflict("2026-12-01", "10:00", "10:30") is None


def test_find_conflict_exact_boundary_touch_is_not_a_conflict(store):
    # [10:00, 10:30) and [10:30, 11:00) share only an instant, not a range.
    store.create_event("2026-12-01", "10:00", "10:30", "Standup")

    assert store.find_conflict("2026-12-01", "10:30", "11:00") is None


def test_find_conflict_rejects_end_before_start(store):
    with pytest.raises(CalendarStoreError):
        store.find_conflict("2026-12-01", "10:30", "10:00")


def test_suggest_slots_no_capacity_returns_fewer_than_n(store):
    # Only one 30-min gap available in the whole business day.
    store.create_event("2026-12-01", "09:00", "16:30", "Long block")

    slots = store.suggest_slots("2026-12-01", 30, n=3)

    assert slots == ["16:30"]


def test_corrupted_store_file_raises_jsondecodeerror_on_read(tmp_path):
    # Documents the contract calendar_agent.py's nodes rely on to catch
    # and degrade from a corrupted store file (see its StoreUnavailable
    # tuple) rather than this surfacing as some other, unhandled shape.
    import json

    store_path = tmp_path / "events.json"
    store_path.write_text("{not valid json!!!")
    store = CalendarStore(store_path)

    with pytest.raises(json.JSONDecodeError):
        store.list_events("2026-12-01")
