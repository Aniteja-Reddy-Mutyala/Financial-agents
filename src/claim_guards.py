"""Code guarantees that a model-written reply does not misstate what an agent
actually did (GitHub #48). Pure functions over the answer text and the agent's
structured result; each returns the answer unchanged when nothing contradicts
the record, and the agent's own template rendering of the result otherwise.
Never raises.
"""
import re

# A sentence promising a follow-up the local simulation cannot deliver.
_PROMISE_SENTENCE = re.compile(
    r"[^.!?\n]*\b(?:you(?:'ll|\s+will)\s+(?:be\s+)?(?:notified|alerted|informed|contacted|emailed|receive\s+(?:a|an)\s+(?:notification|email|alert|update))"
    r"|(?:we|i)(?:'ll|\s+will)\s+(?:notify|alert|inform|contact|email)\s+you"
    r"|(?:notification|email|alert|update)\s+will\s+be\s+sent\s+to\s+you"
    r"|will\s+be\s+notified)\b[^.!?\n]*[.!?]?",
    re.IGNORECASE,
)


def strip_unsupported_promises(text: str) -> str:
    """Drop "you will be notified"-style sentences: nothing here can notify anyone."""
    if not text or not _PROMISE_SENTENCE.search(text):
        return text
    cleaned = _PROMISE_SENTENCE.sub("", text)
    cleaned = re.sub(r"[ \t]+\n", "\n", cleaned)
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    return re.sub(r"\n{3,}", "\n\n", cleaned).strip() or text


_BOOKED_CLAIM = re.compile(
    r"\b(?:is|has\s+been|have\s+been|was|now|been)\s+(?:successfully\s+)?(?:booked|scheduled|confirmed|added|set(?:\s+up)?)\b"
    r"|\ball\s+set\b|\bI(?:'ve|\s+have)\s+(?:booked|scheduled|added)\b|\bbooked\s+(?:for|at)\b",
    re.IGNORECASE,
)
_NOT_BOOKED_CLAIM = re.compile(
    r"\bno\s+further\b|\balready\s+(?:been\s+)?(?:scheduled|booked|exists?)\b|\bnothing\s+(?:was\s+)?(?:booked|scheduled|done|added)\b"
    r"|\b(?:not|n't|couldn't|unable|failed)\b[^.]{0,30}\b(?:book|booked|schedule|scheduled)\b",
    re.IGNORECASE,
)
_NEGATED = re.compile(r"\b(?:not|never|n't|unable|cannot|can't|couldn't|isn't|wasn't)\b", re.IGNORECASE)


def calendar_answer_matches_result(answer: str, result: dict) -> bool:
    """True unless the reply contradicts the calendar result: a booking claimed
    when nothing was booked (conflict / availability check), or a booking
    denied when one was just made."""
    if not answer or not isinstance(result, dict):
        return True
    if "booked_event" in result:
        return not _NOT_BOOKED_CLAIM.search(answer)
    if "free" in result:  # a check or a conflict: nothing was created
        for sentence in re.split(r"(?<=[.!?])\s+", answer):
            if _BOOKED_CLAIM.search(sentence) and not _NEGATED.search(sentence):
                return False
    return True


# A sign-off the store refused must never read like a success or a no-op.


def rejected_signoff_answer(reason: str) -> str:
    return (
        f"I did not sign off that document: {reason}. Nothing was changed. "
        "(Local demo document review log — nothing was sent to a real reviewer.)"
    )


_ESCALATE_CUE = re.compile(r"\bescalat\w*|\b(?:notify|alert|inform)\b", re.IGNORECASE)


def case_notification_gap_note(query: str, subtasks: list, results: list) -> str:
    """A code-built note when the user asked to escalate/notify about a case but
    the plan only updated the case record (the Case agent never notifies)."""
    if not _ESCALATE_CUE.search(query or ""):
        return ""
    agents = {s.get("agent") for s in subtasks}
    if "case" not in agents or "notification" in agents:
        return ""
    case_ok = [r for r in results if r.get("agent") == "case" and r.get("status", "ok") == "ok"]
    if not case_ok:
        return ""
    return (
        "Note: only the case record was updated; no notification was sent or logged for the compliance officer. "
        "Ask me to notify them if you want one."
    )
