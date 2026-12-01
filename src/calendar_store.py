"""Local-simulation calendar — no OAuth, no real calendar API. Scope
confirmed with the user before this was built (see CLAUDE.md's "Target
end product"): a local JSON-file-backed store standing in for a real
calendar service, same reasoning research_agent.py's `ddgs` precedent
set (free/no-auth over a paid/OAuth integration for this demo).

Stdlib only (`json`/`datetime`) — no new dependency, unlike the Research
agent's `ddgs`/`pypdf` additions, since there's no external service here
at all.

Events are plain dicts: `{"date": "YYYY-MM-DD", "start_time": "HH:MM",
"end_time": "HH:MM", "title": str, "attendees": [str, ...]}`. Times are
24-hour "HH:MM" strings compared lexicographically, which works because
they're always zero-padded and same-length — no `datetime.time` parsing
needed for ordering.
"""
import json
from pathlib import Path

DEFAULT_STORE_PATH = Path(__file__).resolve().parent.parent / "data" / "calendar_events.json"
DEFAULT_BUSINESS_HOURS = ("09:00", "17:00")
DEFAULT_SLOT_MINUTES_STEP = 30


class CalendarStoreError(Exception):
    """Raised for a malformed request (e.g. end_time <= start_time) —
    never for "no results"/"no availability", which are normal, well-
    formed outcomes represented as empty lists/None, not errors."""


def _to_minutes(hhmm: str) -> int:
    hours, minutes = hhmm.split(":")
    return int(hours) * 60 + int(minutes)


def _to_hhmm(total_minutes: int) -> str:
    return f"{total_minutes // 60:02d}:{total_minutes % 60:02d}"


def _overlaps(start_a, end_a, start_b, end_b) -> bool:
    return start_a < end_b and start_b < end_a


class CalendarStore:
    """JSON-file-backed local calendar. `path` defaults to
    `data/calendar_events.json`, auto-created (empty) on first use —
    pass a `tmp_path`-based path in tests so they never touch the real
    file (see tests/test_calendar_store.py)."""

    def __init__(self, path=None):
        self.path = Path(path) if path else DEFAULT_STORE_PATH
        if not self.path.exists():
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._write([])

    def _read(self) -> list:
        with open(self.path) as f:
            return json.load(f)

    def _write(self, events: list) -> None:
        with open(self.path, "w") as f:
            json.dump(events, f, indent=2)

    def list_events(self, date: str) -> list:
        """Events on `date`, sorted by start_time."""
        events = [e for e in self._read() if e["date"] == date]
        return sorted(events, key=lambda e: e["start_time"])

    def find_conflict(self, date: str, start_time: str, end_time: str):
        """The first existing event on `date` that overlaps
        [start_time, end_time), or None if the slot is free."""
        start_min, end_min = _to_minutes(start_time), _to_minutes(end_time)
        if end_min <= start_min:
            raise CalendarStoreError(f"end_time {end_time!r} must be after start_time {start_time!r}")
        for event in self.list_events(date):
            if _overlaps(start_min, end_min, _to_minutes(event["start_time"]), _to_minutes(event["end_time"])):
                return event
        return None

    def suggest_slots(self, date: str, duration_minutes: int, business_hours=DEFAULT_BUSINESS_HOURS, n: int = 3) -> list:
        """Up to `n` free `start_time` strings of `duration_minutes` each,
        within `business_hours`, scanned in
        DEFAULT_SLOT_MINUTES_STEP-minute increments. Returns fewer than
        `n` (possibly none) if the day is too booked — never raises for
        "no availability", a normal outcome, not an error."""
        day_start, day_end = _to_minutes(business_hours[0]), _to_minutes(business_hours[1])
        busy = [(_to_minutes(e["start_time"]), _to_minutes(e["end_time"])) for e in self.list_events(date)]
        slots = []
        cursor = day_start
        while cursor + duration_minutes <= day_end and len(slots) < n:
            candidate_end = cursor + duration_minutes
            if not any(_overlaps(cursor, candidate_end, b_start, b_end) for b_start, b_end in busy):
                slots.append(_to_hhmm(cursor))
            cursor += DEFAULT_SLOT_MINUTES_STEP
        return slots

    def create_event(self, date: str, start_time: str, end_time: str, title: str, attendees=None) -> dict:
        """Persists a new event and returns it. Does NOT itself check for
        conflicts — callers (calendar_agent.py's book_event_node) are
        expected to call find_conflict first; kept separate so a caller
        that already knows the slot is free doesn't pay for a second
        lookup, and so double-booking is a deliberate choice this layer
        allows rather than a hidden validation rule a future caller could
        trip over."""
        event = {
            "date": date,
            "start_time": start_time,
            "end_time": end_time,
            "title": title,
            "attendees": list(attendees) if attendees else [],
        }
        events = self._read()
        events.append(event)
        self._write(events)
        return event


if __name__ == "__main__":
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        store = CalendarStore(Path(tmp) / "events.json")
        store.create_event("2026-12-01", "10:00", "10:30", "Standup", ["team@example.com"])
        print("events:", store.list_events("2026-12-01"))
        print("conflict at 10:15-10:45:", store.find_conflict("2026-12-01", "10:15", "10:45"))
        print("free slots (30min):", store.suggest_slots("2026-12-01", 30))
