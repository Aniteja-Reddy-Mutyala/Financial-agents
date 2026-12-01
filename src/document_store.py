"""Local-simulation FDA/HIPAA document review sign-off tracker — no real
document management or e-signature system. A local JSON-file-backed store
(same pattern as notification_store.py) where a record/access-log is
submitted for review by a *simulated* reviewer role, then approved or
rejected. Nothing is ever sent to a real person.

Stdlib only. Documents are plain dicts: `{"id": int, "title": str,
"doc_type": "fda_record"|"hipaa_access_log"|"other", "reviewer": str,
"status": "pending"|"approved"|"rejected", "notes": str,
"case_id": int|None, "created": "YYYY-MM-DDTHH:MM:SS",
"reviewed_at": str|None}`.
"""
import json
from datetime import datetime
from pathlib import Path

DEFAULT_STORE_PATH = Path(__file__).resolve().parent.parent / "data" / "documents.json"
VALID_DOC_TYPES = {"fda_record", "hipaa_access_log", "other"}
VALID_STATUSES = {"pending", "approved", "rejected"}
VALID_DECISIONS = {"approved", "rejected"}

# Simulated reviewer roles (fictional, not real people) and the default
# reviewer when a submission doesn't name one.
VALID_REVIEWERS = {"Records Analyst", "Compliance Manager", "Chief Compliance Officer"}
DOC_TYPE_ROUTING = {
    "fda_record": "Compliance Manager",
    "hipaa_access_log": "Chief Compliance Officer",
    "other": "Records Analyst",
}


class DocumentStoreError(Exception):
    """Raised for a malformed request (missing title, unknown doc type/
    status/reviewer/decision, unknown or already-reviewed document id) —
    never for "no results", represented as an empty list."""


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def normalize_reviewer(name):
    """Case-insensitive match against the simulated reviewer roles; None
    if it isn't one (callers then route by doc type)."""
    wanted = (name or "").strip().lower()
    for reviewer in VALID_REVIEWERS:
        if reviewer.lower() == wanted:
            return reviewer
    return None


class DocumentStore:
    """JSON-file-backed local document review log. `path` defaults to
    `data/documents.json`, auto-created (empty) on first use."""

    def __init__(self, path=None):
        self.path = Path(path) if path else DEFAULT_STORE_PATH
        if not self.path.exists():
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._write([])

    def _read(self) -> list:
        with open(self.path) as f:
            return json.load(f)

    def _write(self, documents: list) -> None:
        with open(self.path, "w") as f:
            json.dump(documents, f, indent=2)

    def submit_document(
        self, title: str, doc_type: str = "other", reviewer: str = None, notes: str = "", case_id: int = None
    ) -> dict:
        """Persists a new "pending" document and returns it. With no
        `reviewer`, it's routed by `doc_type` via DOC_TYPE_ROUTING."""
        if not title or not title.strip():
            raise DocumentStoreError("a document needs a title")
        if doc_type not in VALID_DOC_TYPES:
            raise DocumentStoreError(f"unknown doc type {doc_type!r} — expected one of {sorted(VALID_DOC_TYPES)}")
        if reviewer is None:
            reviewer = DOC_TYPE_ROUTING[doc_type]
        elif reviewer not in VALID_REVIEWERS:
            raise DocumentStoreError(f"unknown reviewer {reviewer!r} — expected one of {sorted(VALID_REVIEWERS)}")
        documents = self._read()
        document = {
            "id": max((d["id"] for d in documents), default=0) + 1,
            "title": title.strip(),
            "doc_type": doc_type,
            "reviewer": reviewer,
            "status": "pending",
            "notes": notes,
            "case_id": case_id,
            "created": _now(),
            "reviewed_at": None,
        }
        documents.append(document)
        self._write(documents)
        return document

    def get_document(self, document_id: int) -> dict:
        for d in self._read():
            if d["id"] == document_id:
                return d
        raise DocumentStoreError(f"no document with id {document_id}")

    def review_document(self, document_id: int, decision: str, notes: str = "") -> dict:
        """Signs off a pending document ("approved"/"rejected"), appending
        `notes` to its notes. Raises DocumentStoreError for an unknown id,
        an invalid decision, or a document that was already reviewed."""
        if decision not in VALID_DECISIONS:
            raise DocumentStoreError(f"unknown decision {decision!r} — expected one of {sorted(VALID_DECISIONS)}")
        documents = self._read()
        for d in documents:
            if d["id"] == document_id:
                if d["status"] != "pending":
                    raise DocumentStoreError(f"document {document_id} was already {d['status']}")
                d["status"] = decision
                d["reviewed_at"] = _now()
                if notes and notes.strip():
                    d["notes"] = f"{d['notes']}\n{notes.strip()}".strip()
                self._write(documents)
                return d
        raise DocumentStoreError(f"no document with id {document_id}")

    # Alias matching the "sign off" wording.
    sign_off = review_document

    @staticmethod
    def _check_filters(status, doc_type, reviewer):
        if status is not None and status not in VALID_STATUSES:
            raise DocumentStoreError(f"unknown status {status!r} — expected one of {sorted(VALID_STATUSES)}")
        if doc_type is not None and doc_type not in VALID_DOC_TYPES:
            raise DocumentStoreError(f"unknown doc type {doc_type!r} — expected one of {sorted(VALID_DOC_TYPES)}")
        if reviewer is not None and reviewer not in VALID_REVIEWERS:
            raise DocumentStoreError(f"unknown reviewer {reviewer!r} — expected one of {sorted(VALID_REVIEWERS)}")

    def _filtered(self, status, doc_type, reviewer):
        self._check_filters(status, doc_type, reviewer)
        return [
            d
            for d in self._read()
            if (status is None or d["status"] == status)
            and (doc_type is None or d["doc_type"] == doc_type)
            and (reviewer is None or d["reviewer"] == reviewer)
        ]

    def list_documents(self, status: str = None, doc_type: str = None, reviewer: str = None, limit: int = 10) -> list:
        """Up to `limit` documents (optionally filtered), newest first."""
        documents = self._filtered(status, doc_type, reviewer)
        documents.sort(key=lambda d: (d["created"], d["id"]), reverse=True)
        return documents[:limit]

    def search_documents(
        self, query: str, status: str = None, doc_type: str = None, reviewer: str = None, limit: int = 10
    ) -> list:
        """Documents whose title or notes contain `query` (case-insensitive
        substring), newest first. An empty `query` with no filter matches
        nothing; with a filter (status/doc_type/reviewer) it matches every
        document passing the filter."""
        documents = self._filtered(status, doc_type, reviewer)
        query = query.strip().lower()
        if not query and status is None and doc_type is None and reviewer is None:
            return []
        if query:
            documents = [d for d in documents if query in d["title"].lower() or query in d["notes"].lower()]
        documents.sort(key=lambda d: (d["created"], d["id"]), reverse=True)
        return documents[:limit]


if __name__ == "__main__":
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        store = DocumentStore(Path(tmp) / "documents.json")
        d = store.submit_document("Q3 audit trail export", "fda_record", notes="21 CFR 11 review")
        print("routed to:", d["reviewer"])
        store.review_document(d["id"], "approved", "looks complete")
        print(store.list_documents("approved"))
