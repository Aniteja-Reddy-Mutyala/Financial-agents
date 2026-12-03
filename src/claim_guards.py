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


# A "NN CFR <section or Part>" citation in a grounded answer that was never retrieved is invented
# (GitHub #41: "17 CFR Part 250" for a SOX question). Sections the system's own hints named count as supported.
_CFR_CITE = re.compile(r"\b(\d{1,2}) CFR (?:Part |§ ?)?(\d+)(?:\.(\d+[A-Za-z0-9]*(?:-\d+)?))?")


def _unsupported_cite(match, supported_ids) -> bool:
    title, part, sec = match.group(1), match.group(2), match.group(3)
    return not any(
        i.startswith(f"{title} CFR {part}.") and (sec is None or i == f"{title} CFR {part}.{sec}") for i in supported_ids
    )


def strip_unretrieved_citations(answer: str, retrieved_ids, hints: str = "") -> str:
    """Remove sentences that cite a CFR section/Part outside `retrieved_ids` (and the hints' own cites).
    Returns the answer unchanged if nothing is unsupported or removing would leave it empty. Never raises."""
    try:
        supported = {str(i) for i in retrieved_ids or []}
        supported |= {
            f"{m.group(1)} CFR {m.group(2)}.{m.group(3)}" for m in _CFR_CITE.finditer(hints or "") if m.group(3)
        }
        sentences = re.split(r"(?<=[.!?])\s+(?=[A-Z\"'(])", answer or "")
        kept = [s for s in sentences if not any(_unsupported_cite(m, supported) for m in _CFR_CITE.finditer(s))]
        if len(kept) == len(sentences) or not kept:
            return answer
        return " ".join(kept)
    except Exception:
        return answer


# A time period ("five years", "30 days") in the answer that no retrieved excerpt or system hint states is
# invented (GitHub #41: audit workpapers "retained for five years" from a section about disclosure controls).
_NUMWORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
             "twelve": 12, "fifteen": 15, "twenty": 20, "thirty": 30, "sixty": 60, "ninety": 90}
_DURATION = re.compile(
    r"\b(\d+|" + "|".join(_NUMWORDS) + r")(?:\s+|-)(?:(?:calendar|business|consecutive|working)\s+)?(year|month|week|day)s?\b", re.I
)
ASKS_DURATION = re.compile(r"\bhow (?:long|many (?:years?|months?|days?|weeks?))\b|\bretention period\b|\bhow soon\b|\bwithin how\b", re.I)


def durations(text) -> set:
    out = set()
    for m in _DURATION.finditer(str(text or "")):
        n = m.group(1).lower()
        out.add((int(n) if n.isdigit() else _NUMWORDS[n], m.group(2).lower()))
    return out


def unsupported_durations(answer, evidence_texts, hints: str = "") -> set:
    """Time periods stated in `answer` that appear in no evidence text and no hint. Never raises."""
    try:
        supported = durations(hints)
        for t in evidence_texts or []:
            supported |= durations(t)
        return durations(answer) - supported
    except Exception:
        return set()


# #52: a document-status reply must not contradict the tracker (a pending document described as
# "reviewed and approved", or a document id that is not in the result).
_DOC_STATUS_WORD = re.compile(r"\b(approved|rejected|pending)\b", re.IGNORECASE)
_DOC_NEGATION = re.compile(
    r"n't\b|\b(?:not|no|never|nobody|none|neither|nor|awaiting|until|if|once|whether|unless|before)\b", re.IGNORECASE
)
_DOC_ID_REF = re.compile(r"#\s*(\d+)|\b(?:documents?|docs?|reviews?)\s*(?:#|no\.?|number|id)?\s*(\d+)\b", re.IGNORECASE)


def _doc_ids(text: str) -> set:
    return {int(m.group(1) or m.group(2)) for m in _DOC_ID_REF.finditer(text or "")}


def document_answer_matches_result(answer: str, result: dict, request_text: str = "") -> bool:
    """True unless the reply contradicts the document result: it names a document id that is neither in
    the result nor in the user's own request, or asserts (un-negated) a status that the mentioned
    document(s), or any listed document, does not have. Never raises (fails open on odd input)."""
    try:
        if not answer or not isinstance(result, dict):
            return True
        if not any(k in result for k in ("submitted_document", "reviewed_document", "documents")):
            return True
        docs = [result[k] for k in ("submitted_document", "reviewed_document") if isinstance(result.get(k), dict)]
        docs += [d for d in result.get("documents") or [] if isinstance(d, dict)]
        by_id = {d.get("id"): str(d.get("status")).lower() for d in docs}
        all_statuses = set(by_id.values())
        asked = _doc_ids(request_text)
        # An echo of the user's own words ("... the query 'Is it approved yet?'") is not a status claim.
        answer = re.sub(r"[\"\u201c][^\"\u201d\n]*[\"\u201d]", " ", answer)
        if request_text and len(request_text.strip()) > 3:
            answer = re.sub(re.escape(request_text.strip()), " ", answer, flags=re.IGNORECASE)
        for sentence in re.split(r"(?<=[.!?])\s+|\n", answer):
            for d in docs:  # a title like "Approved vendor list" is not a status claim
                if d.get("title"):
                    sentence = re.sub(re.escape(str(d["title"])), " ", sentence, flags=re.IGNORECASE)
            ids = _doc_ids(sentence)
            if any(i not in by_id and i not in asked for i in ids):
                return False
            claims = {m.group(1).lower() for m in _DOC_STATUS_WORD.finditer(sentence)}
            if not claims or _DOC_NEGATION.search(sentence):
                continue
            allowed = {by_id[i] for i in ids if i in by_id} or all_statuses
            if not claims <= allowed:
                return False
        return True
    except Exception:
        return True
