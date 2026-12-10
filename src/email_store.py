"""Local-simulation email mailbox — no OAuth, no real email service.
Scope confirmed with the user before this was built (see CLAUDE.md's
"Target end product"): a local JSON-file-backed store standing in for
a real email service, same reasoning the Calendar agent's
calendar_store.py set (free/no-auth over a paid/OAuth integration for
this demo) and research_agent.py's `ddgs` precedent before that.

Stdlib only (`json`/`datetime`/`itertools`) — no new dependency, same
as calendar_store.py.

Emails are plain dicts: `{"id": int, "folder": "inbox"|"sent",
"to": str, "from": str, "subject": str, "body": str,
"timestamp": "YYYY-MM-DDTHH:MM:SS"}`. A "send" only ever appends to the
"sent" folder — there is no real recipient to deliver to, so nothing
is ever added to "inbox" by sending (an inbox only gets entries a test
or the demo script seeds directly via `_write`/`create_email` with
folder="inbox", standing in for "mail someone else sent you").
"""
import json
from datetime import datetime
from pathlib import Path

DEFAULT_STORE_PATH = Path(__file__).resolve().parent.parent / "data" / "emails.json"
VALID_FOLDERS = {"inbox", "sent"}


class EmailStoreError(Exception):
    """Raised for a malformed request (e.g. no recipient, unknown
    folder) — never for "no results", a normal, well-formed outcome
    represented as an empty list, not an error."""


class EmailStore:
    """JSON-file-backed local mailbox. `path` defaults to
    `data/emails.json`, auto-created (empty) on first use — pass a
    `tmp_path`-based path in tests so they never touch the real file
    (see tests/test_email_store.py)."""

    def __init__(self, path=None):
        self.path = Path(path) if path else DEFAULT_STORE_PATH
        if not self.path.exists():
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._write([])

    def _read(self) -> list:
        with open(self.path) as f:
            return json.load(f)

    def _write(self, emails: list) -> None:
        with open(self.path, "w") as f:
            json.dump(emails, f, indent=2)

    def create_email(self, folder: str, to: str, sender: str, subject: str, body: str) -> dict:
        """Persists a new email in `folder` ("inbox" or "sent") and
        returns it, with a store-assigned `id` and `timestamp`. Raises
        EmailStoreError for an unknown folder or a missing recipient —
        both malformed requests, never silently coerced."""
        if folder not in VALID_FOLDERS:
            raise EmailStoreError(f"unknown folder {folder!r} — expected one of {sorted(VALID_FOLDERS)}")
        if not to:
            raise EmailStoreError("an email needs a recipient ('to')")

        emails = self._read()
        email = {
            "id": (max((e["id"] for e in emails), default=0) + 1),
            "folder": folder,
            "to": to,
            "from": sender,
            "subject": subject,
            "body": body,
            "timestamp": datetime.now().isoformat(timespec="seconds"),
        }
        emails.append(email)
        self._write(emails)
        return email

    def list_emails(self, folder: str = "inbox", limit: int = 10) -> list:
        """Up to `limit` emails in `folder`, most recent first."""
        if folder not in VALID_FOLDERS:
            raise EmailStoreError(f"unknown folder {folder!r} — expected one of {sorted(VALID_FOLDERS)}")
        emails = [e for e in self._read() if e["folder"] == folder]
        emails.sort(key=lambda e: (e["timestamp"], e["id"]), reverse=True)  # id breaks same-second ties (#30)
        return emails[:limit]

    def search_emails(self, query: str, folder: str = None, limit: int = 10, party: str = "", direction: str = "either") -> list:
        """Emails (optionally restricted to `folder`) whose subject or
        body contains `query` (case-insensitive substring match), most
        recent first, up to `limit`. An empty/whitespace-only `query`
        matches nothing — never "everything" — since that's rarely
        what a user asking to "search" actually wants. Exception: a
        `party` (an address or name, matched case-insensitively against
        the "from" field, the "to" field, or either per `direction` =
        "from" | "to" | "either") is itself a search criterion, so an
        empty `query` with a `party` returns that person's mail."""
        if folder is not None and folder not in VALID_FOLDERS:
            raise EmailStoreError(f"unknown folder {folder!r} — expected one of {sorted(VALID_FOLDERS)}")
        query = query.strip().lower()
        party = (party or "").strip().lower()
        if not query and not party:
            return []

        def _party_ok(e) -> bool:
            if not party:
                return True
            sender, rcpt = e["from"].lower(), e["to"].lower()
            if direction == "from":
                return party in sender
            if direction == "to":
                return party in rcpt
            return party in sender or party in rcpt

        emails = [
            e
            for e in self._read()
            if (folder is None or e["folder"] == folder)
            and _party_ok(e)
            and (not query or query in e["subject"].lower() or query in e["body"].lower())
        ]
        emails.sort(key=lambda e: (e["timestamp"], e["id"]), reverse=True)  # id breaks same-second ties (#30)
        return emails[:limit]


if __name__ == "__main__":
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        store = EmailStore(Path(tmp) / "emails.json")
        store.create_email("sent", "jane@example.com", "me@example.com", "Q3 numbers", "Attached are the Q3 numbers.")
        store.create_email("inbox", "me@example.com", "jane@example.com", "Re: Q3 numbers", "Thanks, looks good.")
        print("sent:", store.list_emails("sent"))
        print("inbox:", store.list_emails("inbox"))
        print("search 'Q3':", store.search_emails("Q3"))
