"""Local-simulation compliance case/ticket tracker — no real case
management system. Scope confirmed with the user before this was built:
a local JSON-file-backed store (same pattern as email_store.py /
calendar_store.py) for BSA/AML SAR-style case tracking across the four
compliance domains.

Stdlib only (`json`/`datetime`) — no new dependency.

Cases are plain dicts: `{"id": int, "title": str, "domain": str,
"priority": "low"|"medium"|"high", "status": "open"|"in_review"|
"escalated"|"closed", "description": str, "notes": [{"timestamp": str,
"text": str}], "created": "YYYY-MM-DDTHH:MM:SS", "updated": same}`.
"""
import json
import re
from datetime import datetime
from pathlib import Path

DEFAULT_STORE_PATH = Path(__file__).resolve().parent.parent / "data" / "cases.json"
VALID_STATUSES = {"open", "in_review", "escalated", "closed"}
VALID_PRIORITIES = {"low", "medium", "high"}
VALID_DOMAINS = {"bsa_aml", "fda", "hipaa", "sox", "other"}


# Words that carry no search signal in "find the structuring case for acct
# 48213 again" — dropped so they can't make an otherwise-right case miss.
_SEARCH_STOPWORDS = {
    "a", "an", "the", "for", "of", "on", "in", "to", "and", "or", "about", "with", "me", "my", "show",
    "find", "search", "look", "up", "again", "case", "cases", "ticket", "tickets", "acct", "account",
    "accounts", "number", "no", "re", "that", "this", "one", "please",
}


def _tokens(text: str) -> list:
    return re.findall(r"[a-z0-9]+", text.lower())


class CaseStoreError(Exception):
    """Raised for a malformed request (missing title, unknown status/
    priority/domain, unknown case id) — never for "no results", a
    normal outcome represented as an empty list."""


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


class CaseStore:
    """JSON-file-backed local case tracker. `path` defaults to
    `data/cases.json`, auto-created (empty) on first use — pass a
    `tmp_path`-based path in tests (see tests/test_case_store.py)."""

    def __init__(self, path=None):
        self.path = Path(path) if path else DEFAULT_STORE_PATH
        if not self.path.exists():
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._write([])

    def _read(self) -> list:
        with open(self.path) as f:
            return json.load(f)

    def _write(self, cases: list) -> None:
        with open(self.path, "w") as f:
            json.dump(cases, f, indent=2)

    def create_case(self, title: str, description: str = "", domain: str = "other", priority: str = "medium") -> dict:
        """Persists a new case with status "open" and returns it."""
        if not title or not title.strip():
            raise CaseStoreError("a case needs a title")
        if domain not in VALID_DOMAINS:
            raise CaseStoreError(f"unknown domain {domain!r} — expected one of {sorted(VALID_DOMAINS)}")
        if priority not in VALID_PRIORITIES:
            raise CaseStoreError(f"unknown priority {priority!r} — expected one of {sorted(VALID_PRIORITIES)}")

        cases = self._read()
        now = _now()
        case = {
            "id": max((c["id"] for c in cases), default=0) + 1,
            "title": title.strip(),
            "domain": domain,
            "priority": priority,
            "status": "open",
            "description": description,
            "notes": [],
            "created": now,
            "updated": now,
        }
        cases.append(case)
        self._write(cases)
        return case

    def get_case(self, case_id: int) -> dict:
        for c in self._read():
            if c["id"] == case_id:
                return c
        raise CaseStoreError(f"no case with id {case_id}")

    def update_case(self, case_id: int, status: str = None, priority: str = None, note: str = None) -> dict:
        """Applies any of a status change, priority change, or an
        appended note to case `case_id` and returns the updated case.
        Raises CaseStoreError for an unknown id/status/priority, or if
        nothing was given to change."""
        if status is None and priority is None and not note:
            raise CaseStoreError("nothing to update — give a status, priority, or note")
        if status is not None and status not in VALID_STATUSES:
            raise CaseStoreError(f"unknown status {status!r} — expected one of {sorted(VALID_STATUSES)}")
        if priority is not None and priority not in VALID_PRIORITIES:
            raise CaseStoreError(f"unknown priority {priority!r} — expected one of {sorted(VALID_PRIORITIES)}")

        cases = self._read()
        for case in cases:
            if case["id"] == case_id:
                now = _now()
                if status is not None:
                    case["status"] = status
                if priority is not None:
                    case["priority"] = priority
                if note:
                    case["notes"].append({"timestamp": now, "text": note})
                case["updated"] = now
                self._write(cases)
                return case
        raise CaseStoreError(f"no case with id {case_id}")

    def list_cases(self, status: str = None, limit: int = 10) -> list:
        """Up to `limit` cases (optionally only those with `status`),
        most recently updated first."""
        if status is not None and status not in VALID_STATUSES:
            raise CaseStoreError(f"unknown status {status!r} — expected one of {sorted(VALID_STATUSES)}")
        cases = [c for c in self._read() if status is None or c["status"] == status]
        cases.sort(key=lambda c: c["updated"], reverse=True)
        return cases[:limit]

    def search_cases(self, query: str, status: str = None, limit: int = 10) -> list:
        """Cases matching every keyword token of `query` (order-independent,
        case-insensitive substring per token, so "48213" matches anywhere
        in the title, description or notes). Filler words ("case", "acct",
        "for", ...) are ignored unless that would leave nothing. `status`
        None searches every status. Most recently updated first; `limit`
        None means no cap. An empty/whitespace-only `query` matches
        nothing — never "everything", same as EmailStore.search_emails."""
        if status is not None and status not in VALID_STATUSES:
            raise CaseStoreError(f"unknown status {status!r} — expected one of {sorted(VALID_STATUSES)}")
        tokens = _tokens(query)
        if not tokens:
            return []
        tokens = [t for t in tokens if t not in _SEARCH_STOPWORDS] or tokens

        def _matches(c):
            hay = " ".join([c["title"], c.get("description") or ""] + [n["text"] for n in c.get("notes", [])]).lower()
            return all(t in hay for t in tokens)

        cases = [c for c in self._read() if (status is None or c["status"] == status) and _matches(c)]
        cases.sort(key=lambda c: c["updated"], reverse=True)
        return cases[:limit]


if __name__ == "__main__":
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        store = CaseStore(Path(tmp) / "cases.json")
        c = store.create_case("Structuring pattern on acct 1234", "Multiple deposits under $10k", "bsa_aml", "high")
        store.update_case(c["id"], status="escalated", note="Referred to compliance officer")
        print("escalated:", store.list_cases("escalated"))
        print("search 'structuring':", store.search_cases("structuring"))
