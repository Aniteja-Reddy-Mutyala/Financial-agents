"""Unit tests for DocumentStore (src/document_store.py) against a
tmp_path store file, never the real data/documents.json."""
import json

import pytest

from document_store import DOC_TYPE_ROUTING, DocumentStore, DocumentStoreError, normalize_reviewer


@pytest.fixture
def store(tmp_path):
    return DocumentStore(tmp_path / "documents.json")


def test_submit_persists_pending_with_defaults(store):
    d = store.submit_document("Audit trail export", "fda_record", notes="21 CFR 11", case_id=3)
    assert d["id"] == 1
    assert d["status"] == "pending"
    assert d["reviewed_at"] is None
    assert d["case_id"] == 3
    assert json.loads(store.path.read_text()) == [d]


@pytest.mark.parametrize("doc_type", sorted(DOC_TYPE_ROUTING))
def test_submit_routes_by_doc_type(store, doc_type):
    assert store.submit_document("x", doc_type)["reviewer"] == DOC_TYPE_ROUTING[doc_type]


def test_submit_explicit_reviewer_overrides_routing(store):
    assert store.submit_document("x", "fda_record", reviewer="Records Analyst")["reviewer"] == "Records Analyst"


def test_ids_increment_and_persist_across_instances(store):
    store.submit_document("a")
    assert DocumentStore(store.path).submit_document("b")["id"] == 2


@pytest.mark.parametrize(
    "kwargs",
    [{"title": ""}, {"title": "  "}, {"title": "x", "doc_type": "bogus"}, {"title": "x", "reviewer": "Bob"}],
)
def test_submit_rejects_bad_input(store, kwargs):
    with pytest.raises(DocumentStoreError):
        store.submit_document(**kwargs)


def test_review_approves_and_appends_notes(store):
    d = store.submit_document("x", notes="initial")
    r = store.review_document(d["id"], "approved", "all good")
    assert r["status"] == "approved"
    assert r["reviewed_at"]
    assert r["notes"] == "initial\nall good"
    assert store.get_document(d["id"])["status"] == "approved"


def test_sign_off_alias_rejects(store):
    d = store.submit_document("x")
    assert store.sign_off(d["id"], "rejected")["status"] == "rejected"


def test_review_errors(store):
    d = store.submit_document("x")
    with pytest.raises(DocumentStoreError):
        store.review_document(99, "approved")
    with pytest.raises(DocumentStoreError):
        store.review_document(d["id"], "maybe")
    store.review_document(d["id"], "approved")
    with pytest.raises(DocumentStoreError, match="already approved"):
        store.review_document(d["id"], "rejected")


def test_get_unknown_raises(store):
    with pytest.raises(DocumentStoreError):
        store.get_document(1)


def test_list_filters_limit_and_order(store):
    a = store.submit_document("a", "fda_record")
    b = store.submit_document("b", "hipaa_access_log")
    store.review_document(a["id"], "approved")
    assert [d["id"] for d in store.list_documents()] == [2, 1]
    assert [d["id"] for d in store.list_documents(status="pending")] == [b["id"]]
    assert [d["id"] for d in store.list_documents(doc_type="fda_record")] == [a["id"]]
    assert [d["id"] for d in store.list_documents(reviewer="Chief Compliance Officer")] == [b["id"]]
    assert len(store.list_documents(limit=1)) == 1


def test_list_invalid_filters_raise(store):
    for kw in ({"status": "x"}, {"doc_type": "x"}, {"reviewer": "x"}):
        with pytest.raises(DocumentStoreError):
            store.list_documents(**kw)


def test_search_matches_title_and_notes_case_insensitively(store):
    store.submit_document("Access Log Q3", notes="snooping")
    store.submit_document("Other", notes="nothing")
    assert [d["id"] for d in store.search_documents("access log")] == [1]
    assert [d["id"] for d in store.search_documents("SNOOP")] == [1]
    assert store.search_documents("zzz") == []


@pytest.mark.parametrize("q", ["", "   "])
def test_search_empty_query_matches_nothing(store, q):
    store.submit_document("a")
    assert store.search_documents(q) == []


@pytest.mark.parametrize("q", ["", "   "])
def test_search_empty_query_with_filter_matches_filter(store, q):
    store.submit_document("a", doc_type="hipaa_access_log")
    store.submit_document("b", doc_type="fda_record")
    assert [d["id"] for d in store.search_documents(q, doc_type="hipaa_access_log")] == [1]


def test_normalize_reviewer():
    assert normalize_reviewer(" records analyst ") == "Records Analyst"
    assert normalize_reviewer("Bob") is None
    assert normalize_reviewer(None) is None


def test_corrupted_file_raises_json_error(tmp_path):
    p = tmp_path / "documents.json"
    p.write_text("{nope")
    with pytest.raises(json.JSONDecodeError):
        DocumentStore(p).list_documents()


def test_default_path_not_touched_with_explicit_path(tmp_path):
    DocumentStore(tmp_path / "sub" / "d.json")
    assert (tmp_path / "sub" / "d.json").exists()
