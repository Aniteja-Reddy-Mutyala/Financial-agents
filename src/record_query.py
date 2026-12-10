"""Shared, deterministic request reading for the Case, Notification and
Document agents (issues #49, #52, #59). The model's parse of a list/search
request was unreliable for things the request text states outright, so these
are decided in code: which record number was named, whether a count was
asked for, how many "most recent" records, and which specific identifier
(an account name such as TEST-ACCT-9999) the user means. Also holds the
honest "Showing N of M" wording and the fixed not-found / count answers.

Pure functions, no I/O, no LLM.
"""
import re
from typing import Optional

CASE_NOUN = r"(?:case|ticket)"
NOTIFICATION_NOUN = r"(?:notification|alert)"
DOCUMENT_NOUN = r"(?:document|doc|review)"

_ID_SUFFIX = r"\s*(?:#|no\.?|number|id)?\s*#?\s*(\d+)\b"
# A request that only reads one record: "show me case 11", "what is the status of
# notification 26", "pull up document 9". "open"/"close"/etc. are deliberately not
# lookup verbs ("open case 11" would be a write).
_LOOKUP_VERB = (
    r"(?:show|display|view|get|fetch|find|look\s*up|lookup|pull\s*up|give|tell|read|retrieve|"
    r"what(?:'s|\s+is|\s+are|\s+was)?|where(?:'s|\s+is)?|status\s+of|details?\s+(?:of|for|on))"
)
# Words that make a request a change or a write, never a plain lookup.
_WRITE_WORDS = re.compile(
    r"\b(?:close|closing|escalat\w*|set|change|update|mark|add|append|move|reassign|acknowledg\w*|ack|"
    r"approve|reject|deny|sign|submit|send|notify|open\s+a|create|reopen)\b",
    re.IGNORECASE,
)


def named_ids(request: str, noun: str) -> list:
    """Every number written right after the noun ("case 11", "case #11", "notification no. 26")."""
    return [int(m) for m in re.findall(rf"\b{noun}s?{_ID_SUFFIX}", request or "", re.IGNORECASE)]


def lookup_id(request: str, noun: str) -> Optional[int]:
    """The record number of a plain "show me <noun> N" request, else None. Needs
    exactly one named number and no write word, so updates and multi-record
    requests still go through the model's parse."""
    text = (request or "").split("\n", 1)[0]
    ids = set(named_ids(text, noun))
    if len(ids) != 1 or _WRITE_WORDS.search(text):
        return None
    bare = re.fullmatch(rf"\s*(?:{noun}\s*)?#?\s*\d+\s*[?.!]*\s*", text, re.IGNORECASE) or re.fullmatch(
        rf"\s*{noun}s?{_ID_SUFFIX}\s*[?.!]*\s*", text, re.IGNORECASE
    )
    verb_led = re.match(rf"\s*(?:please\s+|can\s+you\s+|could\s+you\s+)*{_LOOKUP_VERB}\b", text, re.IGNORECASE)
    return ids.pop() if (bare or verb_led) else None


_COUNT_CUE = re.compile(r"\bhow\s+many\b|\b(?:number|count|total)\s+of\b", re.IGNORECASE)


_LIST_OR_SEARCH_LEAD = re.compile(r"\s*(?:please\s+)?(?:list|search)\b", re.IGNORECASE)


def is_list_or_account_task(task: str) -> bool:
    """A list/search request, or one that names an account: not about one particular
    record, so no record number should be attached to it (#55)."""
    first = (task or "").split("\n", 1)[0]
    if _WRITE_WORDS.search(first):
        return False  # a change to one record keeps its id
    return bool(_LIST_OR_SEARCH_LEAD.match(first)) or bool(identifier_token(first))


def wants_count(request: str) -> bool:
    text = (request or "").split("\n", 1)[0]
    return bool(_COUNT_CUE.search(text)) and not _WRITE_WORDS.search(text)


_NUMBER_WORDS = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
}
_NUM = r"(\d+|" + "|".join(_NUMBER_WORDS) + r")"
_RECENT = r"(?:most\s+recent|latest|newest|last|recent)"
_RECENT_LIMIT = (
    re.compile(rf"\b{_NUM}\s+{_RECENT}\b", re.IGNORECASE),
    re.compile(rf"\b{_RECENT}\s+{_NUM}\b", re.IGNORECASE),
    re.compile(rf"\btop\s+{_NUM}\b", re.IGNORECASE),
)


def recent_limit(request: str) -> Optional[int]:
    """N from "the 3 most recent cases" / "last five notifications"; else None."""
    text = (request or "").split("\n", 1)[0]
    for rx in _RECENT_LIMIT:
        m = rx.search(text)
        if m:
            raw = m.group(1).lower()
            n = int(raw) if raw.isdigit() else _NUMBER_WORDS[raw]
            if n > 0:
                return n
    return None


# A specific identifier the user typed: a hyphenated name that is upper-case or has a
# digit (TEST-ACCT-9999, NONEXISTENT-ZZZ, Q3-LOG), or a number after "acct"/"account".
_HYPHEN_ID = re.compile(r"\b[A-Za-z0-9]+(?:-[A-Za-z0-9]+)+\b")
_ACCOUNT_NUMBER = re.compile(r"\b(?:acct|account)s?\s*(?:#|no\.?|number)?\s*#?\s*([A-Za-z0-9]*\d[A-Za-z0-9-]*)\b", re.IGNORECASE)


def identifier_token(request: str) -> Optional[str]:
    text = (request or "").split("\n", 1)[0]
    for m in _HYPHEN_ID.finditer(text):
        tok = m.group(0)
        if tok.upper() == tok or any(c.isdigit() for c in tok):
            return tok
    m = _ACCOUNT_NUMBER.search(text)
    return m.group(1) if m else None


def matches_identifier(token: str, *texts) -> bool:
    return token.lower() in " ".join(str(t or "") for t in texts).lower()


def sort_recent(items: list, ts_key: str) -> list:
    """Newest first by timestamp, ties broken by the higher id (stores keep ties in
    insertion order, which would put the oldest first)."""
    return sorted(items, key=lambda r: (r.get(ts_key) or "", r.get("id") or 0), reverse=True)


def capped(key: str, items: list, max_listed: int, requested: Optional[int] = None) -> dict:
    """The records to show plus the true total, so a reply can say how many were cut.
    `requested` is a "most recent N" the user asked for; it replaces the default cap."""
    n = requested if requested else max_listed
    out = {key: items[:n], "total": len(items)}
    if requested:
        out["requested_limit"] = requested
    return out


def truncation_notice(result: dict, key: str, noun: str, hint: str) -> str:
    """The honest count line, built from the filtered list - never from the model."""
    total, shown = result.get("total", 0), len(result.get(key, []))
    if total <= shown:
        return ""
    if result.get("requested_limit"):
        return f"(Showing the {shown} most recent of {total} matching {noun}.)"
    return f"(Showing {shown} of {total} matching {noun} — {hint} to see the rest.)"


def count_answer(noun: str, total: int, scope: str = "", breakdown: Optional[dict] = None) -> str:
    """Fixed answer for "how many ...": the count is computed in code."""
    word = noun if total != 1 else noun.rstrip("s")
    verb = "is" if total == 1 else "are"
    line = f"There {verb} {total} {word}{scope}."
    parts = [f"{n} {label}" for label, n in (breakdown or {}).items() if n]
    if parts and total:
        line += " By status: " + ", ".join(parts) + "."
    return line


def not_found_answer(what: str, local_note: str) -> str:
    return f"I couldn't find {what}. Check the number or name and try again. {local_note}"
