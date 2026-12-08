"""Local-simulation compliance notification/escalation log — no real
email/SMS/Slack/pager. Scope: a local JSON-file-backed store (same
pattern as case_store.py / email_store.py) that routes a flagged item to
a *simulated* compliance officer by severity. Nothing is ever delivered
to a real person.

Stdlib only (`json`/`datetime`) — no new dependency.

Notifications are plain dicts: `{"id": int, "subject": str, "body": str,
"severity": "low"|"medium"|"high", "recipient": str, "case_id": int|None,
"status": "sent"|"acknowledged", "created": "YYYY-MM-DDTHH:MM:SS",
"acknowledged_at": str|None}`.
"""
import json
from datetime import datetime
from pathlib import Path

DEFAULT_STORE_PATH = Path(__file__).resolve().parent.parent / "data" / "notifications.json"
VALID_SEVERITIES = {"low", "medium", "high"}
VALID_STATUSES = {"sent", "acknowledged"}

# The simulated escalation ladder: who a notification goes to when the
# request doesn't name a recipient. Fictional roles, not real people.
SEVERITY_ROUTING = {
    "low": "Compliance Analyst",
    "medium": "Compliance Manager",
    "high": "Chief Compliance Officer",
}
VALID_RECIPIENTS = set(SEVERITY_ROUTING.values())
# Inverse of SEVERITY_ROUTING: when a request names a recipient but no
# severity, the notification takes that recipient's own level.
RECIPIENT_DEFAULT_SEVERITY = {recipient: severity for severity, recipient in SEVERITY_ROUTING.items()}


class NotificationStoreError(Exception):
    """Raised for a malformed request (missing subject, unknown severity/
    status/recipient, unknown notification id) — never for "no results",
    a normal outcome represented as an empty list."""


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def normalize_recipient(name):
    """Case-insensitive match of `name` against the simulated officer
    directory; None if it isn't one (callers then route by severity)."""
    wanted = (name or "").strip().lower()
    for recipient in VALID_RECIPIENTS:
        if recipient.lower() == wanted:
            return recipient
    return None


class NotificationStore:
    """JSON-file-backed local notification log. `path` defaults to
    `data/notifications.json`, auto-created (empty) on first use — pass a
    `tmp_path`-based path in tests (see tests/test_notification_store.py)."""

    def __init__(self, path=None):
        self.path = Path(path) if path else DEFAULT_STORE_PATH
        if not self.path.exists():
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._write([])

    def _read(self) -> list:
        with open(self.path) as f:
            return json.load(f)

    def _write(self, notifications: list) -> None:
        with open(self.path, "w") as f:
            json.dump(notifications, f, indent=2)

    def create_notification(
        self, subject: str, body: str = "", severity: str = "medium", recipient: str = None, case_id: int = None
    ) -> dict:
        """Persists a new "sent" notification and returns it. With no
        `recipient`, it's routed by `severity` via SEVERITY_ROUTING."""
        if not subject or not subject.strip():
            raise NotificationStoreError("a notification needs a subject")
        if severity not in VALID_SEVERITIES:
            raise NotificationStoreError(f"unknown severity {severity!r} — expected one of {sorted(VALID_SEVERITIES)}")
        if recipient is None:
            recipient = SEVERITY_ROUTING[severity]
        elif recipient not in VALID_RECIPIENTS:
            raise NotificationStoreError(f"unknown recipient {recipient!r} — expected one of {sorted(VALID_RECIPIENTS)}")

        notifications = self._read()
        notification = {
            "id": max((n["id"] for n in notifications), default=0) + 1,
            "subject": subject.strip(),
            "body": body,
            "severity": severity,
            "recipient": recipient,
            "case_id": case_id,
            "status": "sent",
            "created": _now(),
            "acknowledged_at": None,
        }
        notifications.append(notification)
        self._write(notifications)
        return notification

    def get_notification(self, notification_id: int) -> dict:
        for n in self._read():
            if n["id"] == notification_id:
                return n
        raise NotificationStoreError(f"no notification with id {notification_id}")

    def acknowledge_notification(self, notification_id: int) -> dict:
        """Marks a notification acknowledged (idempotent: re-acknowledging
        keeps the original timestamp) and returns it. Raises
        NotificationStoreError for an unknown id."""
        notifications = self._read()
        for n in notifications:
            if n["id"] == notification_id:
                if n["status"] != "acknowledged":
                    n["status"] = "acknowledged"
                    n["acknowledged_at"] = _now()
                    self._write(notifications)
                return n
        raise NotificationStoreError(f"no notification with id {notification_id}")

    @staticmethod
    def _check_filters(status, recipient, severity=None):
        if severity is not None and severity not in VALID_SEVERITIES:
            raise NotificationStoreError(f"unknown severity {severity!r} — expected one of {sorted(VALID_SEVERITIES)}")
        if status is not None and status not in VALID_STATUSES:
            raise NotificationStoreError(f"unknown status {status!r} — expected one of {sorted(VALID_STATUSES)}")
        if recipient is not None and recipient not in VALID_RECIPIENTS:
            raise NotificationStoreError(f"unknown recipient {recipient!r} — expected one of {sorted(VALID_RECIPIENTS)}")

    def list_notifications(
        self, status: str = None, recipient: str = None, limit: int = 10, severity: str = None
    ) -> list:
        """Up to `limit` notifications (optionally only those with
        `status` and/or to `recipient`), newest first."""
        self._check_filters(status, recipient, severity)
        notifications = [
            n
            for n in self._read()
            if (status is None or n["status"] == status)
            and (recipient is None or n["recipient"] == recipient)
            and (severity is None or n["severity"] == severity)
        ]
        notifications.sort(key=lambda n: (n["created"], n["id"]), reverse=True)
        return notifications[:limit]

    def search_notifications(
        self, query: str, status: str = None, recipient: str = None, limit: int = 10, severity: str = None
    ) -> list:
        """Notifications whose subject or body contain `query`
        (case-insensitive substring), newest first. An empty/whitespace
        `query` matches nothing — never "everything", same deliberate
        choice as CaseStore.search_cases."""
        self._check_filters(status, recipient, severity)
        query = query.strip().lower()
        if not query:
            return []
        notifications = [
            n
            for n in self._read()
            if (status is None or n["status"] == status)
            and (recipient is None or n["recipient"] == recipient)
            and (severity is None or n["severity"] == severity)
            and (query in n["subject"].lower() or query in n["body"].lower())
        ]
        notifications.sort(key=lambda n: (n["created"], n["id"]), reverse=True)
        return notifications[:limit]


if __name__ == "__main__":
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        store = NotificationStore(Path(tmp) / "notifications.json")
        n = store.create_notification("Structuring pattern on acct 1234", "Case 1 escalated", "high", case_id=1)
        print("routed to:", n["recipient"])
        store.acknowledge_notification(n["id"])
        print("acknowledged:", store.list_notifications("acknowledged"))
