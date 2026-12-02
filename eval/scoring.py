"""Deterministic scoring helpers for the Compliance eval (no LLM, no network).

Issue #19: the old structural metrics passed junk. `keyword_hit` used raw
substring matching ("sar" matched "sarcasm", "phi" matched "Philadelphia")
and counted keywords the question itself had just restated; and
`citation_domain_correct` only looked at the retrieved citations, so a
template fallback / refusal / near-empty answer still "passed". These helpers
fix that without any model call, and add a section-level retrieval metric.
"""
import re

# Keywords that are intentionally word stems ("certif" -> certify/certified/
# certification, "disclos" -> disclose/disclosure); every other keyword must
# match as a whole token so "sar" no longer matches "sarcasm".
STEM_KEYWORDS = frozenset({"certif", "disclos"})

CITATIONS_FOOTER_RE = re.compile(r"\n\s*Citations:.*\Z", re.S)
MIN_ANSWER_WORDS = 15
# Static fallbacks from src/agents.py (_template_draft / escalate_node's
# SummarizerUnavailable path) — emitted when the answer LLM was down, so the
# "answer" is a raw dump of the evidence, not a response to the question.
TEMPLATE_FALLBACK_RE = re.compile(r"\A\s*Query intent:", re.I)
ESCALATION_FALLBACK_RE = re.compile(r"Could not confidently ground this answer", re.I)
REFUSAL_RE = re.compile(
    r"\A\W*(i\s*(?:'m|am)?\s*(?:sorry|unable|cannot|can't|can not)|"
    r"sorry\b|unfortunately,?\s*i\b|as an ai\b|i (?:do not|don't) have)",
    re.I,
)


def answer_body(answer):
    """The answer text without the trailing 'Citations: ...' footer."""
    return CITATIONS_FOOTER_RE.sub("", answer or "").strip()


def junk_reason(answer):
    """Why this answer is junk (a short tag), or None if it looks like a real
    attempt. Deterministic and deliberately conservative: it flags only
    fallbacks, refusals and near-empty bodies, never judges correctness."""
    if not answer or not answer.strip():
        return "empty"
    if TEMPLATE_FALLBACK_RE.match(answer):
        return "template_fallback"
    if ESCALATION_FALLBACK_RE.search(answer):
        return "escalation_fallback"
    body = answer_body(answer)
    if len(body.split()) < MIN_ANSWER_WORDS:
        return "too_short"
    if REFUSAL_RE.match(body):
        return "refusal"
    return None


def keyword_in_text(keyword, text):
    kw = keyword.lower()
    pattern = r"(?<![a-z0-9])" + re.escape(kw)
    if kw not in STEM_KEYWORDS:
        pattern += r"(?:s|es)?(?![a-z0-9])"  # allow a plural: "electronic record(s)"
    return re.search(pattern, text.lower()) is not None


def informative_keywords(keywords, query):
    """Keywords whose presence in an answer says something: those the
    question did not already contain."""
    return [k for k in keywords if not keyword_in_text(k, query)]


def keyword_hit(keywords, query, answer):
    """True/False, or None when every keyword was already in the question
    (a hit would be an echo, so the case is not measurable by keyword).
    Junk answers never hit."""
    if junk_reason(answer):
        return False
    informative = informative_keywords(keywords, query)
    if not informative:
        return None
    body = answer_body(answer)
    return any(keyword_in_text(k, body) for k in informative)


def citation_domain_correct(citations, prefix, answer):
    """Right CFR family cited AND the answer is not junk."""
    return junk_reason(answer) is None and any(c.startswith(prefix) for c in citations)


def section_hit(expected_sections, retrieved_sections):
    """Section-level retrieval check: any expected section id surfaced."""
    expected = set(expected_sections or [])
    return bool(expected & set(retrieved_sections))


def section_rank(expected_sections, retrieved_sections):
    """1-based rank of the first expected section in the retrieved list
    (best-score first), or None if none surfaced."""
    expected = set(expected_sections or [])
    for i, s in enumerate(retrieved_sections, 1):
        if s in expected:
            return i
    return None
