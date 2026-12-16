"""Case/Ticket agent — a sixth, fully independent domain agent alongside
agents.py's ComplianceAgentGraph, research_agent.py's
ResearchAgentGraph, calendar_agent.py's CalendarAgentGraph, and
email_agent.py's EmailAgentGraph (see .claude/skills/edit-case-agent).
Scope confirmed with the user before this was built: a
**local-simulation** case tracker (src/case_store.py — JSON-file-backed,
no real case-management system) for BSA/AML SAR-style compliance case
tracking with an **open/update/search/list** capability.

Given a request like "open a high priority BSA case for structuring on
account 1234", "escalate case 3 and note it was referred to the
compliance officer", "search cases for structuring", or "list open
cases", it classifies the intent and extracts the fields in one LLM
call, acts on CaseStore, and synthesizes a natural reply.

Graph shape:

    parse_request --[open]----> open_case ---[ok]---> synthesize --> END
    parse_request --[update]--> update_case --[ok]---> synthesize --> END
    parse_request --[search]--> search_cases -[ok]---> synthesize --> END
    parse_request --[list]----> list_cases --[ok]---> synthesize --> END
    parse_request --[help]----> help --> END   (fixed usage text, no LLM/store)
    parse_request --[parse failed / unknown intent]--> parse_error --> END
    (any case-touching node, on a corrupted/unreadable store) --[store error]--> store_error --> END

An `update` naming a case id that doesn't exist is NOT a store error —
it's a normal, well-formed outcome ("rejected") that still goes through
synthesize, so the user is told which id was wrong.

Deliberately does NOT share the other agents' state or node functions,
but DOES share agent_common.py's default_llm()/log_step()/Langfuse
helpers and the `.chat()` method BedrockSummarizer/GroqSummarizer
already expose.
"""
import json
import re
from types import SimpleNamespace
from typing import List, Optional, TypedDict, Union

from langgraph.graph import END, StateGraph

from agent_common import STATUS_FAILED, STATUS_OK, cut_at_boundary
from agent_common import as_text
from agent_common import default_llm as _default_llm
from agent_common import get_langfuse_handler as _get_langfuse_handler
from agent_common import log_step as _log
from agent_common import strip_count_claims as _strip_count_claims
from agent_common import traced_invocation as _traced_invocation
from bedrock_llm import BedrockSummarizer, BedrockUnavailable
from case_prompts import (
    CASE_SYNTHESIS_SYSTEM_PROMPT,
    PARSE_REQUEST_SYSTEM_PROMPT,
    build_parse_request_message,
    build_synthesis_message,
)
from case_store import (
    VALID_DOMAINS,
    VALID_PRIORITIES,
    VALID_STATUSES,
    CaseStore,
    CaseStoreError,
)
from groq_llm import GroqSummarizer, GroqUnavailable
from openai_llm import OpenAISummarizer, OpenAIUnavailable
from anthropic_llm import AnthropicSummarizer, AnthropicUnavailable
from record_query import (
    CASE_NOUN,
    capped,
    count_answer,
    identifier_token,
    lookup_id,
    matches_identifier,
    named_ids,
    not_found_answer,
    recent_limit,
    sort_recent,
    truncation_notice,
    wants_count,
    _LOOKUP_VERB,
    _WRITE_WORDS,
)

Chatter = Union[BedrockSummarizer, GroqSummarizer, OpenAISummarizer, AnthropicSummarizer]
ChatterUnavailable = (BedrockUnavailable, GroqUnavailable, OpenAIUnavailable, AnthropicUnavailable)
# A corrupted/unreadable data/cases.json (OSError, bad JSON) or a
# malformed store request (CaseStoreError) — degrade to a static answer,
# never crash .handle(). Same convention as email_agent.py.
StoreUnavailable = (OSError, json.JSONDecodeError, CaseStoreError)

VALID_INTENTS = {"open", "update", "search", "list", "help"}

# How many cases a list/search reply shows. The store is asked for everything
# so the reply can say "showing N of M" instead of silently dropping the rest.
MAX_LISTED = 10

# Keyword -> domain, applied in code when the model leaves an "open" request's
# domain as "other"/unset (models often did for structuring/SAR cases). Only a
# single unambiguous domain wins; a request matching several stays "other".
DOMAIN_CUES = {
    "bsa_aml": re.compile(
        r"\b(structuring|structured deposits?|smurfing|layering|sars?|suspicious activity|money laundering|"
        r"laundering|aml|bsa|ctr|kyc|ofac|sanctions?|currency transaction|"
        r"wire transfers?|shell (compan(y|ies)|entit(y|ies)|corporations?)|cash[- ]intensive|"
        r"high[- ]risk (jurisdictions?|countr(y|ies))|correspondent banking)\b",
        re.IGNORECASE,
    ),
    "hipaa": re.compile(r"\b(hipaa|phi|protected health|patient (records?|data)|privacy rule)\b", re.IGNORECASE),
    "fda": re.compile(r"\b(fda|21 cfr|part 11|electronic (records?|signatures?)|e-?records?)\b", re.IGNORECASE),
    "sox": re.compile(r"\b(sox|sarbanes|internal controls?|financial reporting)\b", re.IGNORECASE),
}


def _derive_domain(*texts) -> Optional[str]:
    """The one compliance domain whose keywords appear in `texts`, else None."""
    text = " ".join(t for t in texts if t)
    hits = [d for d, rx in DOMAIN_CUES.items() if rx.search(text)]
    return hits[0] if len(hits) == 1 else None


# Priority/status a list/search request names in plain words (#49: the model
# parse sometimes dropped "high priority", leaking medium cases). Exactly one
# distinct level wins; none or several keep the model's parse.
_PRIORITY_CUES = {
    "high": re.compile(r"\b(high[- ]?priority|priority[: ]+high|urgent|critical)\b", re.IGNORECASE),
    "medium": re.compile(r"\b(medium|normal)[- ]?priority\b|\bpriority[: ]+medium\b", re.IGNORECASE),
    "low": re.compile(r"\b(low[- ]?priority|priority[: ]+low)\b", re.IGNORECASE),
}
# Any wording that could be naming a priority (looser than the cues above, which pick the
# level). A model-parsed priority is kept only if the request says something like this (#55).
_PRIORITY_WORDS = re.compile(r"\b(?:priorit\w*|high\w*|medium|low\w*|urgent|critical|important|severe|serious)\b", re.IGNORECASE)
_STATUS_CUES = {
    "open": re.compile(r"\b(open|unresolved|outstanding|active)\b", re.IGNORECASE),
    "in_review": re.compile(r"\bin[ _-]review\b", re.IGNORECASE),
    "escalated": re.compile(r"\bescalated\b", re.IGNORECASE),
    "closed": re.compile(r"\b(closed|resolved)\b", re.IGNORECASE),
}


# A domain filter on a list request only when the request names the domain outright
# (#59: "list the open high priority BSA cases" included a domain-"other" case).
_DOMAIN_LABELS = {
    "bsa_aml": re.compile(r"\b(bsa|aml|bsa[/_-]aml)\b", re.IGNORECASE),
    "fda": re.compile(r"\bfda\b", re.IGNORECASE),
    "hipaa": re.compile(r"\bhipaa\b", re.IGNORECASE),
    "sox": re.compile(r"\bsox\b", re.IGNORECASE),
}

_LOCAL_NOTE = "(Local demo case tracker — not connected to a real case management system.)"


_LOOKUP_ANYWHERE = re.compile(rf"\b{_LOOKUP_VERB}\b", re.IGNORECASE)


def _lookup_case_id(request: str) -> Optional[int]:
    """The case number of a request that reads exactly one case by number (#119).
    Beyond a lookup-verb-led "show me case 11", a lookup verb anywhere counts
    ("did the notes get saved? show me case 34 with notes"), as long as exactly one
    case number is named and nothing in it is a write."""
    case_id = lookup_id(request, CASE_NOUN)
    if case_id is not None:
        return case_id
    text = (request or "").split("\n", 1)[0]
    ids = set(named_ids(text, CASE_NOUN))
    if len(ids) == 1 and not _WRITE_WORDS.search(text) and _LOOKUP_ANYWHERE.search(text):
        return ids.pop()
    return None


def _lookup_parse(request: str) -> Optional[dict]:
    """A plain "show me case 11" is read in code, with no model call (#59)."""
    case_id = _lookup_case_id(request)
    if case_id is None:
        return None
    if identifier_token(request):
        # "show me the cases on account 5521 (regarding case 1)": the account is the
        # request, the case number is a stray hint (#55); let the parse search the account.
        return None
    return {
        "intent": "search", "record_id": case_id, "title": "", "description": "", "note": "", "query": "",
        "domain": None, "priority": None, "status": None,
    }


def _derive_one(cues: dict, request: str) -> Optional[str]:
    hits = [k for k, rx in cues.items() if rx.search(request)]
    return hits[0] if len(hits) == 1 else None


# --- Note grounding (a code guarantee, fail open) ----------------------------
# The Orchestrator appends an earlier answer to the task as a labelled block
# ("[earlier result]", "[prior turn's result]", "[result of step N, agent]",
# "[<agent> result]"). A weaker parse model sometimes copies the instruction
# ("Summarizing the research findings on ...") into `note` instead of the
# findings. If the note adds nothing from the block, store an excerpt of it.
_BLOCK_MARKER = re.compile(
    r"^\[(?:earlier result|prior turn's result|result of step \d+, \w+|\w+ result)\]\s*$", re.M | re.I
)
_AGENT_TAG = re.compile(r"\[(\w+)\]")
_NOTE_EXCERPT_CHARS = 600
_MIN_NEW_WORDS = 3


def _long_words(text: str) -> set:
    return {w for w in re.findall(r"[a-z]{7,}", (text or "").lower())}


def _prior_content(request: str):
    """(instruction_text, content) when the request carries an earlier-result
    block, else None. Case/notification segments of a composed answer are
    dropped: they describe the tracker, not the findings."""
    first = _BLOCK_MARKER.search(request)
    if not first:
        return None
    instruction = request[: first.start()]
    content = _BLOCK_MARKER.sub("\n", request[first.start():])
    parts = _AGENT_TAG.split(content)  # [pre, tag, text, tag, text, ...]
    if len(parts) > 1:
        kept = [parts[0]] + [parts[i + 1] for i in range(1, len(parts) - 1, 2) if parts[i].lower() not in ("case", "notification")]
        content = " ".join(kept)
    content = re.sub(r"[#*`>_]+", " ", content)
    content = re.sub(r"\s+", " ", content).strip()
    return (instruction, content) if content else None


def _ground_note(note: str, request: str) -> str:
    """Return `note`, or an excerpt of the earlier result when `note` brings
    in fewer than _MIN_NEW_WORDS distinctive words from it beyond the
    instruction's own wording. Never raises; any doubt returns `note`."""
    try:
        found = _prior_content(request)
        if not found or not note:
            return note
        instruction, content = found
        new = (_long_words(note) - _long_words(instruction)) & _long_words(content)
        if len(new) >= _MIN_NEW_WORDS:
            return note
        excerpt = cut_at_boundary(content, _NOTE_EXCERPT_CHARS)
        if len(excerpt) < len(content):
            excerpt += " ..."
        return f"From the earlier result: {excerpt}"
    except Exception:
        return note


# Words that make a requested status/priority change believable. For an update
# the model's value is only trusted if the user's own words (not an appended
# earlier-result block) say so (#72: "add a note" flipped a case to escalated).
_UPDATE_STATUS_CUES = {
    "open": re.compile(r"\b(re-?open\w*|open|active)\b", re.IGNORECASE),
    "in_review": re.compile(r"\breview\w*", re.IGNORECASE),
    "escalated": re.compile(r"\bescalat\w*", re.IGNORECASE),
    "closed": re.compile(r"\b(clos\w*|resolv\w*|done|finish\w*|complet\w*|dismiss\w*)\b", re.IGNORECASE),
}
_UPDATE_PRIORITY_CUES = re.compile(r"\b(high|medium|low|urgent|critical|priority|prioriti[sz]e|raise|lower|bump)\b", re.IGNORECASE)


def _ground_update_fields(parsed: dict, request: str) -> list:
    """Drops a status/priority the user's own wording doesn't support; returns trace notes."""
    block = _BLOCK_MARKER.search(request)
    own = request[: block.start()] if block else request
    notes = []
    status = _clean(parsed.get("status"), VALID_STATUSES)
    if status and not _UPDATE_STATUS_CUES[status].search(own):
        notes.append(f"ignored unstated status {status!r} on update")
        parsed["status"] = None
    priority = _clean(parsed.get("priority"), VALID_PRIORITIES)
    if priority and not _UPDATE_PRIORITY_CUES.search(own):
        notes.append(f"ignored unstated priority {priority!r} on update")
        parsed["priority"] = None
    return notes


_QUERY_FILLER = {
    "account", "accounts", "acct", "case", "cases", "ticket", "tickets", "number", "for", "on", "the", "of", "about",
    "regarding", "related", "to", "all", "any", "and", "with", "existing",
}


def _topic_words(query, token: str) -> str:
    """What is left of the model's search query once the account and filler words are
    taken out: the words that would narrow the search beyond the account."""
    drop = set(re.findall(r"[a-z0-9]+", str(token).lower())) | _QUERY_FILLER
    return " ".join(w for w in re.findall(r"[a-z0-9]+", str(query or "").lower()) if w not in drop)


def _validated_topic(topic, request: str, original_query: str) -> str:
    """The model's `topic` words, kept only if every word appears in the task AND in the
    user's own message (so a topic the Planner invented does not narrow a search, #55).
    Plain text only; anything odd returns ""."""
    try:
        words = re.findall(r"[a-z0-9]{3,}", str(topic or "").lower())
        if not words or len(words) > 4:
            return ""
        for text in (request, original_query or request):
            have = set(re.findall(r"[a-z0-9]+", (text or "").split("\n", 1)[0].lower()))
            if not all(w in have for w in words):
                return ""
        return " ".join(words)
    except Exception:
        return ""


_NOTE_WORD = re.compile(r"\bnotes?\b|\bnoting\b|\bnoted\b", re.IGNORECASE)


def _supported_open_note(note: str, request: str) -> str:
    """A note on an "open" request is kept only when the user's own first line asks for a
    note and most of the note's words are in that line (#119); else "" (never invented)."""
    first = (request or "").split("\n", 1)[0]
    if not note or not _NOTE_WORD.search(first):
        return ""
    words = re.findall(r"[a-z0-9]{3,}", note.lower())
    have = set(re.findall(r"[a-z0-9]+", first.lower()))
    if not words or sum(w in have for w in words) < 0.6 * len(words):
        return ""
    return note


# Phrasings where the user's own first line asks for a note on a new case (#119).
_NOTE_TEXT_PATTERNS = [
    re.compile(r"\bput\s+(.+?)\s+(?:in|into|on)\s+(?:the\s+)?(?:case\s+)?notes?\b", re.IGNORECASE),
    re.compile(r"\badd(?:ing)?\s+(?:a\s+|the\s+)?(?:case\s+)?note\s*(?::|-|that|saying|reading)?\s*(.+)", re.IGNORECASE),
    re.compile(r"\bnote\s+that\s+(.+)", re.IGNORECASE),
    re.compile(r"\bwith\s+(?:a\s+|the\s+)?note\s*(?::|-|that|saying|reading)?\s*(.+)", re.IGNORECASE),
]
_NOTE_ASK = re.compile(
    r"\b(?:in|into|to|on)\s+the\s+(?:case\s+)?notes?\b|\b(?:add|put|include|record|save|log)\w*\s+(?:a\s+|the\s+)?(?:case\s+)?notes?\b"
    r"|\bnote\s+that\b|\bwith\s+(?:a\s+|the\s+)note\b",
    re.IGNORECASE,
)


def _requested_open_note(request: str) -> tuple:
    """Text-matching BACKSTOP for the typed note schema: (asked, text) read from any line of
    the user's own words by a few fixed phrasings ("" text when none could be read). Never raises (#119)."""
    try:
        asked = False
        for line in _own_request(request).split("\n"):
            asked = asked or bool(_NOTE_ASK.search(line))
            for pat in _NOTE_TEXT_PATTERNS:
                m = pat.search(line)
                if m:
                    text = re.sub(r"^(?:the|a)\s+", "", m.group(1).strip(" \t.,;:-\"'"), flags=re.IGNORECASE)
                    text = text.strip(" \t.,;:-\"'")
                    if text:
                        return True, text
        return asked, ""
    except Exception:
        return False, ""


# Evidence the user asked for a note (#119 schema): the quote must hold a note word AND an
# ask ("add ... to the notes", "Note:", "with a note", "note that"), not just mention notes.
_EVIDENCE_ASK = re.compile(
    r"\b(?:add|put|include|record|save|log|mention|jot|write|make|attach|append|enter|store)\w*\b.*\b(?:notes?|noting)\b"
    r"|\bnotes?\b\s*[:\-]"
    r"|\b(?:in|into|to|on)\s+(?:the\s+)?(?:case\s+)?notes?\b"
    r"|\bwith\s+(?:a\s+|the\s+)?notes?\b"
    r"|\bnote\s+(?:that|saying|reading)\b",
    re.IGNORECASE,
)
_NOTE_CUE_WORDS = {"note", "notes", "add", "put", "the", "case", "with", "saying", "that", "include", "record", "save", "log"}


def _squash(text: str) -> str:
    return re.sub(r"\s+", " ", str(text or "")).strip().lower()


def _own_request(request: str) -> str:
    """The user's own words: everything before an appended earlier-result block."""
    block = _BLOCK_MARKER.search(request or "")
    return (request[: block.start()] if block else (request or ""))


def _read_open_note(note_obj, request: str) -> tuple:
    """Validates the model's typed note {evidence, text} for an "open" request against the
    request (#119). Returns (asked, text, trace_notes). The evidence must be a verbatim quote of
    the user's own words that asks for a note; the text is kept only if most of its words are in
    the user's own words. Evidence that fails means the model did not show a note was asked for
    (asked False); evidence that passes with unsupported/empty text means asked but nothing
    usable (asked True, text ""). Never raises."""
    try:
        if not isinstance(note_obj, dict):
            return False, "", []
        evidence = as_text(note_obj.get("evidence")).strip()
        text = as_text(note_obj.get("text")).strip()
        own = _squash(_own_request(request))
        notes = []
        if not evidence:
            if text:
                notes.append(f"note {text!r} has no evidence quote; ignored")
            return False, "", notes
        if _squash(evidence) not in own or not _EVIDENCE_ASK.search(evidence):
            notes.append(f"note evidence {evidence!r} is not a note request in the user's words; ignored")
            return False, "", notes
        words = [w for w in re.findall(r"[a-z0-9]{3,}", text.lower()) if w not in _NOTE_CUE_WORDS]
        have = set(re.findall(r"[a-z0-9]+", own))
        if not words or sum(w in have for w in words) < 0.6 * len(words):
            if text:
                notes.append(f"note text {text!r} is not supported by the request; dropped")
            return True, "", notes
        return True, text, notes
    except Exception:
        return False, "", []


def _query_is_case_number(query: str, request: str) -> Optional[int]:
    """The case id when a model "search" query is only filler words plus the number the
    request names as a case ("case 34"); such a query must never be text-searched (#119)."""
    text = (request or "").split("\n", 1)[0]
    ids = set(named_ids(text, CASE_NOUN))
    if len(ids) != 1 or _WRITE_WORDS.search(text):
        return None
    left = [w for w in re.findall(r"[a-z0-9]+", str(query or "").lower()) if w not in _QUERY_FILLER]
    only = ids.copy().pop()
    return only if left and all(w.isdigit() and int(w) == only for w in left) else None


# Issue #122: "close the last one on that list" closed #18 instead of #15. The
# case agent never sees the list, so a positional word cannot be mapped to an id
# by the model: the id must come from the user's own words (or from a list block
# attached to the request). Otherwise ask, and write nothing.
_ORDINALS = {
    "first": 0, "top": 0, "1st": 0, "second": 1, "2nd": 1, "third": 2, "3rd": 2, "fourth": 3, "4th": 3,
    "fifth": 4, "5th": 4, "sixth": 5, "6th": 5, "seventh": 6, "7th": 6, "eighth": 7, "8th": 7,
    "ninth": 8, "9th": 8, "tenth": 9, "10th": 9, "last": -1, "final": -1, "bottom": -1,
}
_POSITION_WORD = "|".join(sorted(_ORDINALS, key=len, reverse=True) + ["next", "previous", "middle", r"\d+(?:st|nd|rd|th)"])
_POSITIONAL = re.compile(
    rf"\b(?:{_POSITION_WORD})\s+(?:one|case|ticket|item|entry|result|record|line)\b"
    r"|\b(?:one|case|ticket|item|entry)\s+(?:at|on|in|from)\s+the\s+(?:end|bottom|top|start|beginning)\b"
    r"|\b(?:on|in|from|of)\s+(?:that|the|this)\s+list\b"
    r"|\bone\s+(?:above|below)\b",
    re.IGNORECASE,
)
_POSITION_PICK = re.compile(rf"\b({'|'.join(sorted(_ORDINALS, key=len, reverse=True))})\b", re.IGNORECASE)
_REGARDING_SUFFIX = re.compile(r"\s*\(regarding case \d+\)\s*$", re.IGNORECASE)
_EXPLICIT_ID = re.compile(r"\b(?:case|ticket|id)\s*(?:number|no\.?|id)?\s*#?\s*(\d+)\b|#\s*(\d+)\b", re.IGNORECASE)
_LISTED_ID = re.compile(r"#\s*(\d+)\b")
_CASE_REF_KINDS = {"number", "positional", "description", "none"}

CLARIFY_ANSWER = (
    "Which case do you mean? I can't tell from \"{words}\" which case it is, so I haven't changed anything. "
    "Please give me the case number, for example 'close case 15'.\n" + _LOCAL_NOTE
)


def _user_words(request: str, original_query: str = "") -> str:
    """The user's own wording: no earlier-result block, no orchestrator '(regarding case N)' suffix."""
    return _REGARDING_SUFFIX.sub("", _own_request(request)).strip() + (" " + original_query if original_query else "")


def _listed_ids(request: str) -> list:
    """Ids shown in an earlier-result block attached to the request, in display order."""
    block = _BLOCK_MARKER.search(request or "")
    seen: list = []
    for m in _LISTED_ID.finditer(request[block.start():] if block else ""):
        if int(m.group(1)) not in seen:
            seen.append(int(m.group(1)))
    return seen


def _case_ref_positional(case_ref, words: str) -> bool:
    """True when the model's typed case_ref says positional AND its evidence quote is in the user's words."""
    if not isinstance(case_ref, dict) or case_ref.get("kind") != "positional":
        return False
    evidence = _squash(as_text(case_ref.get("evidence")))
    return bool(evidence) and evidence in _squash(words)


def _wants_positional(request: str, original_query: str, case_ref) -> bool:
    words = _user_words(request, original_query)
    return bool(_POSITIONAL.search(words)) or _case_ref_positional(case_ref, words)


def _check_update_target(parsed: dict, request: str, original_query: str, case_ref) -> tuple:
    """(clarify_words_or_None, trace_notes). Sets parsed['case_id'] when a position resolves
    against a listed block. Never raises; any doubt about the target means ask."""
    try:
        words = _user_words(request, original_query)
        explicit = {int(a or b) for a, b in _EXPLICIT_ID.findall(words)}
        case_id = parsed["case_id"]
        positional = _wants_positional(request, original_query, case_ref)
        if positional and case_id not in explicit:
            listed = _listed_ids(request)
            pick = _POSITION_PICK.search(_POSITIONAL.search(words).group(0)) if _POSITIONAL.search(words) else None
            if listed and pick and _ORDINALS[pick.group(1).lower()] in range(-1, len(listed)):
                resolved = listed[_ORDINALS[pick.group(1).lower()]]
                parsed["case_id"] = resolved
                return None, [f"position {pick.group(1)!r} resolved to #{resolved} from the listed ids {listed} (model said {case_id})"]
            return words.strip(), [f"positional reference in {words.strip()!r} but no case number or list to resolve it; asking (model said {case_id})"]
        if case_id is None or (case_id not in explicit and not re.search(rf"(?<!\d){case_id}(?!\d)", request)):
            return words.strip(), [f"case id {case_id} appears nowhere in the request; asking instead of writing"]
        return None, []
    except Exception as exc:
        return (request or "that")[:120], [f"could not check the update target ({exc}); asking instead of writing"]


def clarify_node(state: "CaseState") -> dict:
    """An ambiguous update target: ask which case, from code. No LLM call, no store write."""
    words = state["parsed"].get("clarify_words") or "that"
    trace = _log(state, "CaseSummarizer", "ambiguous update target — asked which case (no store write)")
    return {"answer": CLARIFY_ANSWER.format(words=words[:120]), "status": STATUS_OK, "trace": trace}


class CaseState(TypedDict, total=False):
    request: str
    original_query: str
    parsed: dict
    result: dict
    answer: str
    status: str
    trace: List[str]


# --- Node functions ---------------------------------------------------------


def _clean(value, valid: set):
    """Normalizes an optional enum-like field: the valid value if it is
    one, else None (the LLM returns "" for "not specified")."""
    return value if value in valid else None


def parse_request_node(state: CaseState, *, llm: Chatter) -> dict:
    direct = _lookup_parse(state["request"])
    if direct:
        trace = _log(state, "CaseOrchestrator", f"lookup of case {direct['record_id']} read in code -> {direct}")
        return {"parsed": direct, "trace": trace}
    missing_open_title = False
    case_ref = None
    update_notes: list = []
    note_obj = None
    try:
        raw = llm.chat(PARSE_REQUEST_SYSTEM_PROMPT, build_parse_request_message(state["request"]))
        parsed = json.loads(raw)
        intent = parsed.get("intent")
        if intent not in VALID_INTENTS:
            raise ValueError(f"malformed parse result: {parsed!r}")
        # typed note {evidence, text}: kept aside for "open" validation; "note" holds its text meanwhile
        note_obj = parsed.get("note") if isinstance(parsed.get("note"), dict) else None
        if note_obj is not None:
            parsed["note"] = as_text(note_obj.get("text"))
        if intent == "open" and not as_text(parsed.get("title")).strip():
            missing_open_title = True
            raise ValueError(f"'open' request had no title: {parsed!r}")
        case_ref = parsed.pop("case_ref", None)
        if intent == "update":
            try:
                parsed["case_id"] = int(parsed.get("case_id"))
            except (TypeError, ValueError):
                if not _wants_positional(state["request"], state.get("original_query") or "", case_ref):
                    raise ValueError(f"'update' request named no case id: {parsed!r}")
                parsed["case_id"] = None  # a position, not a number: _check_update_target resolves or asks
            update_notes = _ground_update_fields(parsed, state["request"])
            has_change = (
                _clean(parsed.get("status"), VALID_STATUSES)
                or _clean(parsed.get("priority"), VALID_PRIORITIES)
                or as_text(parsed.get("note")).strip()
            )
            if not has_change:
                raise ValueError(f"'update' request changed nothing: {parsed!r}")
    except (BedrockUnavailable, GroqUnavailable, OpenAIUnavailable, AnthropicUnavailable, ValueError, json.JSONDecodeError, AttributeError) as exc:
        # Nothing structured to route on — covers both "the LLM call
        # itself failed" and "it returned something we can't act on."
        if not wants_count(state["request"]):
            parsed = {"intent": "unavailable", "error": str(exc)}
            if missing_open_title:
                parsed["open_without_title"] = True
            trace = _log(state, "CaseOrchestrator", f"parse failed ({exc})")
            return {"parsed": parsed, "trace": trace}
        # "How many cases in total?" is answerable in code even when the parse failed (#59).
        parsed = {"intent": "list"}
        intent = "list"

    if intent == "update":
        clarify_words, target_notes = _check_update_target(parsed, state["request"], state.get("original_query") or "", case_ref)
        update_notes = update_notes + target_notes
        if clarify_words is not None:
            trace = _log(state, "CaseOrchestrator", f"update target unclear -> {target_notes}")
            return {"parsed": {"intent": "clarify", "clarify_words": clarify_words}, "trace": trace}

    parsed["title"] = as_text(parsed.get("title")).strip()
    parsed["description"] = parsed.get("description") or ""
    parsed["note"] = _ground_note(as_text(parsed.get("note")).strip(), state["request"])
    parsed["query"] = as_text(parsed.get("query"))
    notes = []
    schema_asked = False
    if intent == "open" and note_obj is not None:
        schema_asked, schema_text, why = _read_open_note(note_obj, state["request"])
        notes.extend(why)
        parsed["note"] = schema_text  # the validated schema text replaces whatever the model put in text
        if schema_text:
            notes.append(f"note {schema_text!r} kept: evidence {as_text(note_obj.get('evidence'))!r} is in the request")
    if intent == "open" and parsed["note"] and note_obj is None:
        kept = _supported_open_note(parsed["note"], state["request"])
        if not kept:
            notes.append(f"dropped note {parsed['note']!r} on open: the request does not ask for it")
        parsed["note"] = kept
    if intent == "open":
        asked, derived = _requested_open_note(state["request"])
        asked = asked or schema_asked
        parsed["note_requested"] = asked
        if asked and not parsed["note"] and derived:
            # Backstop: the model gave no usable note; read it from the request wording.
            parsed["note"] = derived
            notes.append(f"note {derived!r} read from the request wording (backstop)")
        if parsed["note"]:
            desc_words = set(re.findall(r"[a-z0-9]{3,}", parsed["description"].lower()))
            note_words = set(re.findall(r"[a-z0-9]{3,}", parsed["note"].lower()))
            if note_words and note_words <= desc_words and len(desc_words) <= len(note_words) + 6:
                notes.append("description mostly repeats the note; cleared")
                parsed["description"] = ""
    if intent == "search":
        by_number = _query_is_case_number(parsed["query"], state["request"])
        if by_number is not None:
            parsed["record_id"] = by_number
            notes.append(f"search query {parsed['query']!r} is only case number {by_number}; looking up by id")
    # Only an "open" request has a domain — defaulting it to "other" for
    # update/search/list too leaked a meaningless value into the synthesis
    # message, and the model narrated it ("under the 'other' domain").
    domain = _clean(parsed.get("domain"), VALID_DOMAINS)
    if intent == "open":
        if domain in (None, "other"):
            derived = _derive_domain(parsed["title"], parsed["description"], state["request"])
            if derived:
                domain = derived
        parsed["domain"] = domain or "other"
    else:
        parsed["domain"] = None
    # None = "not specified". For "open", priority defaults to medium
    # in open_case_node; for "update"/"list"/"search" it's a filter/
    # change only if the request actually named one.
    parsed["priority"] = _clean(parsed.get("priority"), VALID_PRIORITIES)
    parsed["status"] = _clean(parsed.get("status"), VALID_STATUSES)
    if intent in ("list", "search") and parsed.get("record_id") is None:
        # Code guarantee (#49): the request's own wording decides the filters.
        for field, cues in (("priority", _PRIORITY_CUES), ("status", _STATUS_CUES)):
            derived = _derive_one(cues, state["request"])
            if field == "status" and derived is None and parsed[field] and not any(
                rx.search(state["request"]) for rx in _STATUS_CUES.values()
            ):
                # The request names no status at all: "list every case" is every status (#59).
                derived = "" 
            if field == "priority" and derived is None and parsed[field] and not _PRIORITY_WORDS.search(state["request"]):
                # Same for priority: none named means no priority filter (#55).
                derived = ""
            if derived is not None and (derived or None) != parsed[field]:
                notes.append(f"{field} filter set to {derived or None!r} from the request wording (model said {parsed[field]!r})")
                parsed[field] = derived or None
        if wants_count(state["request"]):
            parsed["count_only"] = True
        parsed["limit"] = recent_limit(state["request"])
        token = identifier_token(state["request"])
        if token:
            # "list all cases for TEST-ACCT-9999" is a search for that account (#59).
            notes.append(f"identifier {token!r} named in the request; searching for it")
            parsed["intent"] = intent = "search"
            # The account comes from the request, never from the model's query; a topic
            # word narrows only if the user said it too (#55: "5521 structuring" hid cases).
            topic = _validated_topic(_topic_words(parsed["query"], token), state["request"], state.get("original_query") or "")
            parsed["query"] = f"{token} {topic}".strip()
            if topic:
                notes.append(f"topic {topic!r} kept: in the user's own words")
        if parsed["intent"] == "list" and not parsed.get("count_only"):
            labels = [d for d, rx in _DOMAIN_LABELS.items() if rx.search(state["request"])]
            if len(labels) == 1:
                parsed["domain"] = labels[0]
    trace = _log(state, "CaseOrchestrator", f"parsed -> {parsed}")
    for note in notes + update_notes:
        trace = _log({"trace": trace}, "CaseOrchestrator", note)
    return {"parsed": parsed, "trace": trace}


def route_after_parse(state: CaseState) -> str:
    intent = state["parsed"].get("intent")
    if intent == "clarify":
        return "clarify"
    if intent in VALID_INTENTS:
        return intent
    return "parse_error"


def parse_error_node(state: CaseState) -> dict:
    error = state["parsed"].get("error", "unknown")
    # The raw parse error (it can embed the whole parsed dict) goes to the
    # trace only, not the user-facing answer.
    if state["parsed"].get("open_without_title"):
        # A how-to like "how can I add a case" parses as open with no title:
        # guide the user instead of sounding like an error.
        answer = (
            "To add a case, tell me a title (and optionally a priority and domain), e.g. "
            "'open a high priority BSA case for structuring on account 1234'."
        )
        trace = _log(state, "CaseSummarizer", f"parse error ({error}) — open without title, guidance answer")
        return {"answer": answer, "status": STATUS_FAILED, "trace": trace}
    answer = (
        "I couldn't understand that case request well enough to act on it. "
        "Could you rephrase it — a title for a new case, or a case number and "
        "what to change for an update? You can also ask me to search or list cases."
    )
    trace = _log(state, "CaseSummarizer", f"parse error ({error}) — static fallback answer")
    return {"answer": answer, "status": STATUS_FAILED, "trace": trace}


HELP_ANSWER = (
    "Here is what I can do with cases:\n"
    "  - Open a case: give a title, optionally a priority and domain, e.g. "
    "'open a high priority BSA case for structuring on account 1234'.\n"
    "  - Update a case: name the case number and what to change, e.g. "
    "'escalate case 3 and note it was referred to the compliance officer'.\n"
    "  - Search cases: e.g. 'search cases for structuring'.\n"
    "  - List cases: e.g. 'list open cases'.\n"
    + _LOCAL_NOTE
)


def help_node(state: CaseState) -> dict:
    """A how-to question: fixed usage text from code. No LLM call, no store access."""
    trace = _log(state, "CaseSummarizer", "help intent — fixed usage answer (no LLM call, no store access)")
    return {"answer": HELP_ANSWER, "status": STATUS_OK, "trace": trace}


def store_error_node(state: CaseState) -> dict:
    error = state["result"].get("error", "unknown")
    answer = (
        "I couldn't reach the local case tracker, so I can't open or look up cases right now "
        f"(reason: {error}). Please try again in a moment."
    )
    trace = _log(state, "CaseSummarizer", "case store error — static fallback answer")
    return {"answer": answer, "status": STATUS_FAILED, "trace": trace}


def route_after_store_op(state: CaseState) -> str:
    return "store_error" if "error" in state["result"] else "synthesize"


def open_case_node(state: CaseState, *, case_store: CaseStore) -> dict:
    p = state["parsed"]
    try:
        case = case_store.create_case(p["title"], p["description"], p["domain"], p["priority"] or "medium")
    except StoreUnavailable as exc:
        trace = _log(state, "CaseSummarizer", f"case store unavailable ({exc})")
        return {"result": {"error": str(exc)}, "trace": trace}
    result = {"opened_case": case}
    trace = _log(state, "CaseSummarizer", f"opened case: {case}")
    if p.get("note"):
        # The note asked for on open is saved with the case (#119); a failure is reported, not hidden.
        try:
            result["opened_case"] = case_store.update_case(case["id"], note=p["note"])
            trace = _log({"trace": trace}, "CaseSummarizer", f"saved note on new case #{case['id']}")
        except StoreUnavailable as exc:
            result["note_not_saved"] = p["note"]
            trace = _log({"trace": trace}, "CaseSummarizer", f"note not saved on case #{case['id']} ({exc})")
    elif p.get("note_requested"):
        result["note_missing"] = True  # asked for a note but none could be read: say so, never imply one
        trace = _log({"trace": trace}, "CaseSummarizer", f"note requested but none derived for case #{case['id']}")
    return {"result": result, "trace": trace}


def update_case_node(state: CaseState, *, case_store: CaseStore) -> dict:
    p = state["parsed"]
    try:
        case = case_store.update_case(p["case_id"], status=p["status"], priority=p["priority"], note=p["note"])
    except (OSError, json.JSONDecodeError) as exc:
        trace = _log(state, "CaseSummarizer", f"case store unavailable ({exc})")
        return {"result": {"error": str(exc)}, "trace": trace}
    except CaseStoreError as exc:
        # A well-formed request the store can't honor (e.g. no such case
        # id) — a normal outcome, not an outage; synthesize explains it.
        trace = _log(state, "CaseSummarizer", f"update rejected ({exc})")
        return {"result": {"rejected": str(exc)}, "trace": trace}
    trace = _log(state, "CaseSummarizer", f"updated case: {case}")
    return {"result": {"updated_case": case}, "trace": trace}


def _shape(cases: list, p: dict) -> dict:
    """Filters applied in code, newest first, then the cap and the true total (#49, #59)."""
    if p.get("domain"):
        cases = [c for c in cases if c["domain"] == p["domain"]]
    cases = sort_recent(_by_priority(cases, p["priority"]), "updated")
    out = capped("cases", cases, MAX_LISTED, p.get("limit"))
    if p.get("count_only"):
        out["count_only"] = True
        out["breakdown"] = {s: sum(1 for c in cases if c["status"] == s) for s in sorted(VALID_STATUSES)}
    return out


def _by_priority(cases: list, priority: Optional[str]) -> list:
    """A priority the request named is a filter applied in code (#49)."""
    return [c for c in cases if c["priority"] == priority] if priority else cases


def _truncation_notice(result: dict) -> str:
    return truncation_notice(result, "cases", "cases", "narrow by status or a search term")


def _lookup_result(case_store: CaseStore, case_id: int) -> dict:
    try:
        case = case_store.get_case(case_id)
    except CaseStoreError:
        return {"cases": [], "total": 0, "query": f"case {case_id}", "not_found": f"case #{case_id}"}
    return {"cases": [case], "total": 1, "query": f"case {case_id}"}


def search_cases_node(state: CaseState, *, case_store: CaseStore) -> dict:
    p = state["parsed"]
    status = p["status"]
    token = None
    try:
        if p.get("record_id") is not None:
            result = _lookup_result(case_store, p["record_id"])
            found = "found" if result["cases"] else "not found"
            trace = _log(state, "CaseRetriever", f"lookup of case {p['record_id']}: {found}")
            return {"result": result, "trace": trace}
        cases = case_store.search_cases(p["query"], status=status, limit=None)
        if not cases and status:
            # A status the parser inferred from words like "what's open" must
            # not hide a case in another status (#31): widen to all statuses.
            cases = case_store.search_cases(p["query"], status=None, limit=None)
            if cases:
                status = None
        token = identifier_token(state["request"])
        if token:
            # A named account must really appear in the case text; a loose token match is not enough.
            cases = [
                c
                for c in cases
                if matches_identifier(token, c["title"], c.get("description"), *[n["text"] for n in c.get("notes", [])])
            ]
    except StoreUnavailable as exc:
        trace = _log(state, "CaseRetriever", f"case store unavailable ({exc})")
        return {"result": {"error": str(exc)}, "trace": trace}
    result = {"query": p["query"], "status": status, "priority": p["priority"], **_shape(cases, p)}
    if token and not result["cases"]:
        result["not_found"] = f"a case matching '{token}'"
    trace = _log(state, "CaseRetriever", f"found {result['total']} case(s) matching {p['query']!r} (status: {status or 'all'})")
    return {"result": result, "trace": trace}


def list_cases_node(state: CaseState, *, case_store: CaseStore) -> dict:
    p = state["parsed"]
    try:
        cases = case_store.list_cases(status=p["status"], limit=None)
    except StoreUnavailable as exc:
        trace = _log(state, "CaseRetriever", f"case store unavailable ({exc})")
        return {"result": {"error": str(exc)}, "trace": trace}
    result = {"status": p["status"], "priority": p["priority"], **_shape(cases, p)}
    trace = _log(state, "CaseRetriever", f"found {result['total']} case(s)")
    return {"result": result, "trace": trace}


def _case_line(c: dict) -> str:
    return f"  • #{c['id']} [{c['status']}, {c['priority']}, {c['domain']}] {c['title']}"


def _open_note_lines(result: dict) -> list:
    """What happened to the note asked for on open, stated from the store's data."""
    if result.get("note_not_saved"):
        return [f"The note was NOT saved ({result['note_not_saved']!r}); add it with an update to this case."]
    notes = result["opened_case"].get("notes") or []
    if notes:
        return [f"Note saved: {notes[-1]['text']}"]
    if result.get("note_missing"):
        return ["No note was saved; you asked for one, so add it with an update to this case."]
    return []


def _lookup_notes_lines(result: dict, request: str) -> list:
    """For a lookup of one case by number, the notes it holds (or that it has none), from the store."""
    if not result.get("cases") or len(result["cases"]) != 1 or result.get("query") != f"case {result['cases'][0]['id']}":
        return []
    c = result["cases"][0]
    if not c.get("notes"):
        return [f"Case #{c['id']} has no notes."]
    return [f"Notes on case #{c['id']}:"] + [f"  - {n['text']}" for n in c["notes"]]


def _lookup_note_texts(result: dict) -> list:
    return [n["text"] for n in result["cases"][0].get("notes", [])]


def _template_draft(state: CaseState) -> str:
    """Non-LLM fallback — branches on which structured result field is
    present, same "render the structured data directly" pattern as the
    other agents' _template_draft."""
    result = state.get("result", {})
    lines = []
    if "opened_case" in result:
        c = result["opened_case"]
        lines.append(f"Opened case #{c['id']}: '{c['title']}' ({c['domain']}, {c['priority']} priority).")
        lines.extend(_open_note_lines(result))
    elif "updated_case" in result:
        c = result["updated_case"]
        lines.append(f"Updated case #{c['id']} '{c['title']}' — now {c['status']}, {c['priority']} priority.")
        if c["notes"]:
            lines.append(f"  Latest note: {c['notes'][-1]['text']}")
    elif "rejected" in result:
        lines.append(f"Couldn't update that case: {result['rejected']}.")
    elif "cases" in result:
        scope = f" with status '{result['status']}'" if result.get("status") else ""
        if "query" in result and not result.get("status"):
            scope = " (searched all statuses)"
        if not result["cases"]:
            if "query" in result:
                lines.append(f"No cases{scope} matching '{result['query']}'.")
            else:
                lines.append(f"No cases{scope}.")
        else:
            lines.append(f"Cases{scope}:")
            lines.extend(_case_line(c) for c in result["cases"])
            if _truncation_notice(result):
                lines.append(_truncation_notice(result))
            lines.extend(_lookup_notes_lines(result, state.get("request", "")))
    else:
        lines.append("Nothing to report.")
    lines.append("(Local demo case tracker — not connected to a real case management system.)")
    return "\n".join(lines)


def _fixed_answer(result: dict, parsed: dict) -> Optional[str]:
    """Answers decided in code, no model call: a record that isn't there, and counts (#52, #59)."""
    if result.get("not_found"):
        return not_found_answer(result["not_found"], _LOCAL_NOTE)
    if result.get("count_only"):
        parts = []
        if result.get("status"):
            parts.append(f"with status '{result['status']}'")
        if result.get("priority"):
            parts.append(f"with {result['priority']} priority")
        if parsed.get("domain"):
            parts.append(f"in the {parsed['domain']} domain")
        scope = (" " + " ".join(parts)) if parts else " in total"
        breakdown = None if result.get("status") else result.get("breakdown")
        return f"{count_answer('cases', result['total'], scope, breakdown)} {_LOCAL_NOTE}"
    return None


def _ensure_lines(answer: str, lines: list, texts: list) -> str:
    """Appends the code-built note lines unless the model's answer already carries every
    note text in `texts` (for "no notes" there is no text: skipped when the answer says so)."""
    if not lines:
        return answer
    low = answer.lower()
    present = all(t.lower() in low for t in texts) if texts else ("no notes" in low or "no note" in low)
    return answer if present else f"{answer}\n" + "\n".join(lines)


def synthesize_node(state: CaseState, *, llm: Chatter) -> dict:
    fixed = _fixed_answer(state["result"], state["parsed"])
    if fixed:
        trace = _log(state, "CaseSummarizer", "answer decided in code (no LLM call)")
        return {"answer": fixed, "trace": trace}
    try:
        answer = llm.chat(CASE_SYNTHESIS_SYSTEM_PROMPT, build_synthesis_message(state["parsed"], state["result"]))
        trace = _log(state, "CaseSummarizer", f"generated via {llm.model_id}")
        # Code guarantee (#34, #49): a count line comes from the filtered list,
        # never from the model - stripped from every answer path.
        answer = _strip_count_claims(answer)
        if "cases" in state["result"]:
            notice = _truncation_notice(state["result"])
            if notice:
                answer = f"{answer}\n{notice}".strip()
            note_lines = _lookup_notes_lines(state["result"], state["request"])
            answer = _ensure_lines(answer, note_lines, _lookup_note_texts(state["result"]) if note_lines else [])
        if "opened_case" in state["result"]:
            oc = state["result"]["opened_case"]
            if state["result"].get("note_not_saved"):
                needed = ["NOT saved"]
            elif state["result"].get("note_missing"):
                needed = ["No note was saved"]
            else:
                needed = [n["text"] for n in (oc.get("notes") or [])[-1:]]
            answer = _ensure_lines(answer, _open_note_lines(state["result"]), needed)
    except ChatterUnavailable as exc:
        answer = _template_draft(state)
        trace = _log(state, "CaseSummarizer", f"LLM unavailable ({exc}); using template fallback")
    return {"answer": answer, "trace": trace}


def _case_id(state: dict) -> Optional[int]:
    """Id of the case this call created or updated, else None (read by the
    orchestrator to link a notification to the case)."""
    result = state.get("result") or {}
    case = result.get("opened_case") or result.get("updated_case")
    return case["id"] if case else None


class CaseAgentGraph:
    def __init__(self, llm: Optional[Chatter] = None, case_store: Optional[CaseStore] = None):
        self.llm = llm or _default_llm()
        self.case_store = case_store or CaseStore()
        self.langfuse_handler = _get_langfuse_handler()
        self.app = self._build_graph()

    def _build_graph(self):
        graph = StateGraph(CaseState)
        graph.add_node("parse_request", lambda s: parse_request_node(s, llm=self.llm))
        graph.add_node("parse_error", parse_error_node)
        graph.add_node("store_error", store_error_node)
        graph.add_node("help", help_node)
        graph.add_node("clarify", clarify_node)
        graph.add_node("open", lambda s: open_case_node(s, case_store=self.case_store))
        graph.add_node("update", lambda s: update_case_node(s, case_store=self.case_store))
        graph.add_node("search", lambda s: search_cases_node(s, case_store=self.case_store))
        graph.add_node("list", lambda s: list_cases_node(s, case_store=self.case_store))
        graph.add_node("synthesize", lambda s: synthesize_node(s, llm=self.llm))

        graph.set_entry_point("parse_request")
        graph.add_conditional_edges(
            "parse_request",
            route_after_parse,
            {"open": "open", "update": "update", "search": "search", "list": "list", "help": "help", "clarify": "clarify", "parse_error": "parse_error"},
        )
        graph.add_edge("parse_error", END)
        graph.add_edge("store_error", END)
        graph.add_edge("help", END)
        graph.add_edge("clarify", END)
        for node in ("open", "update", "search", "list"):
            graph.add_conditional_edges(
                node, route_after_store_op, {"synthesize": "synthesize", "store_error": "store_error"}
            )
        graph.add_edge("synthesize", END)
        return graph.compile()

    def handle(self, request: str, original_query: Optional[str] = None) -> SimpleNamespace:
        with _traced_invocation(
            self.langfuse_handler, "CaseAgentGraph", ["case"], {"request": request}
        ) as (config, set_answer):
            final_state = self.app.invoke({"request": request, "original_query": original_query or "", "trace": []}, config=config)
            set_answer(final_state.get("answer"))
        return SimpleNamespace(**{"status": STATUS_OK, "case_id": _case_id(final_state), **final_state})


if __name__ == "__main__":
    agent = CaseAgentGraph()
    result = agent.handle("open a high priority BSA case for structuring on account 1234")
    print("\n".join(result.trace))
    print("\n--- ANSWER ---\n")
    print(result.answer)
