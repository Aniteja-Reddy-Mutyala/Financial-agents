"""Unit tests for CaseStore's machinery (src/case_store.py) — create/
update/list/search, persistence, and edge cases — against a
tmp_path-based store file, never the real data/cases.json. See
write-compliance-tests for the three-tier coverage pattern.
"""
import json

import pytest

from case_store import CaseStore, CaseStoreError


@pytest.fixture
def store(tmp_path):
    return CaseStore(tmp_path / "cases.json")


# --- Clear-cut ---------------------------------------------------------


def test_create_case_persists_with_defaults(store):
    case = store.create_case("Structuring on acct 1234", "deposits under $10k", "bsa_aml", "high")

    assert case["id"] == 1
    assert case["status"] == "open"
    assert case["priority"] == "high"
    assert case["domain"] == "bsa_aml"
    assert case["notes"] == []
    assert store.get_case(1) == case


def test_create_case_assigns_increasing_ids(store):
    first = store.create_case("One")
    second = store.create_case("Two")

    assert second["id"] == first["id"] + 1


def test_update_case_changes_status_priority_and_appends_note(store):
    case = store.create_case("Case A")

    updated = store.update_case(case["id"], status="escalated", priority="high", note="Referred to officer")

    assert updated["status"] == "escalated"
    assert updated["priority"] == "high"
    assert updated["notes"][0]["text"] == "Referred to officer"
    assert store.get_case(case["id"]) == updated


def test_update_case_notes_accumulate(store):
    case = store.create_case("Case A")
    store.update_case(case["id"], note="first")
    updated = store.update_case(case["id"], note="second")

    assert [n["text"] for n in updated["notes"]] == ["first", "second"]


def test_list_cases_filters_by_status(store):
    a = store.create_case("A")
    store.create_case("B")
    store.update_case(a["id"], status="closed")

    assert [c["title"] for c in store.list_cases("closed")] == ["A"]
    assert [c["title"] for c in store.list_cases("open")] == ["B"]
    assert len(store.list_cases()) == 2


def test_list_cases_sorted_most_recently_updated_first(store):
    store.create_case("Earlier")
    store.create_case("Later")
    cases = store._read()
    cases[0]["updated"] = "2026-01-01T09:00:00"
    cases[1]["updated"] = "2026-01-01T10:00:00"
    store._write(cases)

    assert [c["title"] for c in store.list_cases()] == ["Later", "Earlier"]


def test_search_cases_matches_title_description_and_notes_case_insensitive(store):
    a = store.create_case("Structuring pattern")
    store.create_case("Other", "involves a Wire transfer")
    c = store.create_case("Third")
    store.update_case(c["id"], note="customer mentioned STRUCTURING")

    assert {x["title"] for x in store.search_cases("structuring")} == {"Structuring pattern", "Third"}
    assert [x["title"] for x in store.search_cases("wire")] == ["Other"]
    assert a["id"] == 1


def test_search_cases_restricted_by_status(store):
    a = store.create_case("Structuring A")
    store.create_case("Structuring B")
    store.update_case(a["id"], status="closed")

    assert [c["title"] for c in store.search_cases("structuring", status="closed")] == ["Structuring A"]


def test_persistence_across_instances(tmp_path):
    path = tmp_path / "cases.json"
    CaseStore(path).create_case("Persisted")

    assert CaseStore(path).list_cases()[0]["title"] == "Persisted"


# --- Edge cases ----------------------------------------------------------


def test_list_cases_empty_store_returns_empty_list(store):
    assert store.list_cases() == []


@pytest.mark.parametrize("title", ["", "   "])
def test_create_case_rejects_missing_title(store, title):
    with pytest.raises(CaseStoreError):
        store.create_case(title)


def test_create_case_rejects_unknown_domain_and_priority(store):
    with pytest.raises(CaseStoreError):
        store.create_case("A", domain="tax")
    with pytest.raises(CaseStoreError):
        store.create_case("A", priority="urgent")


def test_update_case_rejects_unknown_id(store):
    with pytest.raises(CaseStoreError):
        store.update_case(99, status="closed")


def test_get_case_rejects_unknown_id(store):
    with pytest.raises(CaseStoreError):
        store.get_case(99)


def test_update_case_rejects_unknown_status_and_priority(store):
    case = store.create_case("A")
    with pytest.raises(CaseStoreError):
        store.update_case(case["id"], status="archived")
    with pytest.raises(CaseStoreError):
        store.update_case(case["id"], priority="urgent")


def test_update_case_rejects_empty_update(store):
    case = store.create_case("A")
    with pytest.raises(CaseStoreError):
        store.update_case(case["id"])


def test_failed_update_leaves_case_unchanged(store):
    case = store.create_case("A")
    with pytest.raises(CaseStoreError):
        store.update_case(case["id"], status="archived", note="should not be saved")

    assert store.get_case(case["id"]) == case


def test_list_and_search_reject_unknown_status(store):
    with pytest.raises(CaseStoreError):
        store.list_cases("archived")
    with pytest.raises(CaseStoreError):
        store.search_cases("x", status="archived")


def test_search_cases_empty_query_matches_nothing(store):
    store.create_case("Structuring")

    assert store.search_cases("") == []
    assert store.search_cases("   ") == []


def test_search_cases_no_match_returns_empty_list(store):
    store.create_case("Structuring")

    assert store.search_cases("nonexistent") == []


def test_corrupted_store_file_raises_jsondecodeerror_on_read(tmp_path):
    # Documents the contract case_agent.py's nodes rely on to degrade
    # from a corrupted store file rather than crash.
    store_path = tmp_path / "cases.json"
    store_path.write_text("{not valid json!!!")

    with pytest.raises(json.JSONDecodeError):
        CaseStore(store_path).list_cases()


def test_search_cases_token_match_order_independent_across_statuses(store):
    c = store.create_case("Suspected Structuring for account 48213")
    store.update_case(c["id"], status="in_review")
    store.create_case("Unrelated wire case on account 7781")

    hits = store.search_cases("find the structuring case for acct 48213 again")
    assert [x["id"] for x in hits] == [c["id"]]
    assert [x["id"] for x in store.search_cases("48213 structuring")] == [c["id"]]
    assert store.search_cases("structuring 99999") == []
