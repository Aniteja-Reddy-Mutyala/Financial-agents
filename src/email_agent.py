"""Email agent — a fifth, fully independent domain agent alongside
agents.py's ComplianceAgentGraph, research_agent.py's
ResearchAgentGraph, and calendar_agent.py's CalendarAgentGraph (see
.claude/skills/edit-email-agent). Scope confirmed with the user before
this was built: a **local-simulation** mailbox (src/email_store.py —
JSON-file-backed, no OAuth/real email API) with a **send/search/list**
capability — parse a natural-language request, act on the local
mailbox, and reply.

Given a request like "send Jane an email about the Q3 numbers",
"search my inbox for the Q3 report", or "what's in my sent folder", it
classifies the intent and extracts recipient/subject/body/query/folder
in one LLM call, acts on EmailStore, and synthesizes a natural reply.

Graph shape:

    parse_request --[intent=send]----> send_email -----[ok]----> synthesize --> END
    parse_request --[intent=search]---> search_emails --[ok]----> synthesize --> END
    parse_request --[intent=list]-----> list_emails ----[ok]----> synthesize --> END
    parse_request --[parse failed / unknown intent]--> parse_error ---> END
    (any mailbox-touching node, on a corrupted/unreadable store) --[store error]--> store_error --> END

Deliberately does NOT share agents.py's/research_agent.py's/
calendar_agent.py's state or node functions, but DOES share
agent_common.py's default_llm()/log_step()/Langfuse helpers (as
`_default_llm`/`_log`/etc. here, same names every other agent uses),
and the `.chat()` method BedrockSummarizer/GroqSummarizer already
expose — no new LLM method needed.
"""
import inspect
import json
import re
from types import SimpleNamespace
from typing import List, Optional, TypedDict, Union

from langgraph.graph import END, StateGraph

from agent_common import STATUS_FAILED, STATUS_OK, quote_in
from agent_common import default_llm as _default_llm
from agent_common import get_langfuse_handler as _get_langfuse_handler
from agent_common import log_step as _log
from agent_common import strip_prose_placeholders as _strip_prose_placeholders
from agent_common import traced_invocation as _traced_invocation
from bedrock_llm import BedrockSummarizer, BedrockUnavailable
from email_prompts import (
    EMAIL_SYNTHESIS_SYSTEM_PROMPT,
    PARSE_REQUEST_SYSTEM_PROMPT,
    build_parse_request_message,
    build_synthesis_message,
)
from email_store import EmailStore, EmailStoreError
from groq_llm import GroqSummarizer, GroqUnavailable
from openai_llm import OpenAISummarizer, OpenAIUnavailable
from anthropic_llm import MAX_TOKENS_LONG_CONTEXT, AnthropicSummarizer, AnthropicUnavailable

Chatter = Union[BedrockSummarizer, GroqSummarizer, OpenAISummarizer, AnthropicSummarizer]
ChatterUnavailable = (BedrockUnavailable, GroqUnavailable, OpenAIUnavailable, AnthropicUnavailable)
# A corrupted/unreadable data/emails.json (OSError, bad JSON) or a
# malformed store request (EmailStoreError) — distinct from
# ChatterUnavailable, but handled the same way: degrade to a static
# answer, never crash .handle(). Mirrors calendar_agent.py's
# StoreUnavailable convention.
StoreUnavailable = (OSError, json.JSONDecodeError, EmailStoreError)

VALID_INTENTS = {"send", "search", "list"}
VALID_FOLDERS = {"inbox", "sent"}
DEMO_FROM_ADDRESS = "me@example.com"


class EmailState(TypedDict, total=False):
    request: str
    context: str  # the one earlier chat turn, plain text (#30); "" when none
    original_query: str  # the user's whole own message, to check typed evidence quotes (#127); "" when none
    parsed: dict
    result: dict
    answer: str
    status: str
    trace: List[str]


# --- Code guarantees around LLM-parsed fields (issue #33) -------------------

_SENT_CUE = re.compile(
    r"\b(i|we)\s+(just\s+|already\s+|recently\s+)?(sent|wrote|emailed|mailed)\b"
    r"|\bsent\s+(mail|folder|items?|messages?|emails?)\b"
    r"|\b(my|the)\s+sent\b|\boutbox\b",
    re.I,
)
_INBOX_CUE = re.compile(r"\b(inbox|received|sent\s+(me|to\s+me|us))\b", re.I)
_SENT_FOLDER_CUE = re.compile(r"\bsent\s+(mail|folder|items?)\b|\b(my|the)\s+sent\b", re.I)

_SEARCH_FILLER = frozenset(
    "a an the and or of in on at to for from with about regarding re me my i we u you your it its is was were "
    "be been do did does can could would should will please pls want need like see show find search look "
    "pull up get check read what whats which that this those these exactly said say says wrote write sent send "
    "email emails mail mails message messages folder inbox any all some there where when how just".split()
)

_INSTRUCTION_PREFIX = re.compile(
    r"^\s*(please\s+)?(tell|let|inform|remind|notify|ask)\s+\w+\s+(know\s+)?(that\s+|to\s+)?",
    re.I,
)
_GREETING = re.compile(r"^\s*(hi|hello|hey|dear|good\s+(morning|afternoon|evening))\b", re.I)
_CLOSING = re.compile(r"(regards|thanks|thank you|sincerely|best|cheers)\s*,?\s*\n?[^\n]*\s*$", re.I)


def _infer_folder(request: str, parsed_folder: str) -> str:
    """Folder is a guarantee computed from the request text, not left
    to the LLM's default: 'what I sent ...' means Sent, even if the
    parse said inbox. Received-style wording ('sent me', 'inbox') wins
    unless the sent folder is named explicitly."""
    if _SENT_FOLDER_CUE.search(request):
        return "sent"
    if _INBOX_CUE.search(request):
        return "inbox"
    if _SENT_CUE.search(request):
        return "sent"
    return parsed_folder if parsed_folder in VALID_FOLDERS else "inbox"


def _keywords(text: str) -> List[str]:
    seen, out = set(), []
    for tok in re.findall(r"[A-Za-z0-9][A-Za-z0-9'\-]*", text.lower()):
        if tok in _SEARCH_FILLER or tok in seen:
            continue
        seen.add(tok)
        out.append(tok)
    return out


def _validated_party(parsed: dict, request: str, context: str = "") -> tuple:
    """(party, direction) for a search about a person/address (#33). The
    parse's `party` is only kept if the user's own words contain it (or, for a
    follow-up, the earlier turn the agent was given, #30) - a party the text
    doesn't support is dropped, never searched. A missing/odd direction means
    either."""
    party = parsed.get("party")
    party = party.strip() if isinstance(party, str) else ""
    if not party or not quote_in(party, request, context):
        return "", "either"
    direction = parsed.get("direction")
    return party, direction if direction in ("from", "to") else "either"


def _search_with_fallback(
    email_store: EmailStore, query: str, request: str, folder: Optional[str], party: str = "", direction: str = "either"
) -> list:
    """Literal query first; on no hits, retry with filler words stripped
    (as a phrase, then every keyword AND-ed independently), so a
    sentence-shaped query never yields a false 'nothing found'. A
    `party` filter (address/name, #33) applies to every attempt; with a
    party and no content query, that person's mail is the answer."""
    pk = {"party": party, "direction": direction}
    if party and not query.strip():
        return email_store.search_emails("", folder=folder, **pk)
    emails = email_store.search_emails(query, folder=folder, **pk) if query.strip() else []
    if emails:
        return emails
    kws = _keywords(query) or ([] if party else _keywords(request))
    if not kws:
        return []
    emails = email_store.search_emails(" ".join(kws), folder=folder, **pk)
    if emails or len(kws) == 1:
        return emails
    by_token = [{e["id"]: e for e in email_store.search_emails(k, folder=folder, limit=10_000, **pk)} for k in kws]
    common = set(by_token[0]).intersection(*by_token[1:])
    return sorted((by_token[0][i] for i in common), key=lambda e: e["timestamp"], reverse=True)[:10]


def _context_party(email_store: EmailStore, context: str) -> str:
    """The one person the user's own earlier words name (#106): "show me the
    emails to Jane, then what did that last one say?" - "that last one" is the
    last of Jane's mail, not of the whole folder. A person counts only if the
    first part of a mailbox address (jane@...) appears as a whole word in the
    user's earlier request (the assistant's reply is not used, it can name
    anyone). Zero or several people -> "" (no guess)."""
    asked = " ".join(ln for ln in context.splitlines() if not ln.lstrip().lower().startswith("assistant:"))
    words = set(re.findall(r"[a-z0-9]+", asked.lower()))
    names = set()
    for folder in VALID_FOLDERS:
        for e in email_store.list_emails(folder=folder, limit=10_000):
            for addr in (e["from"], e["to"]):
                name = re.split(r"[._\-+]", addr.split("@")[0].lower())[0]
                if len(name) >= 3 and name not in _SEARCH_FILLER and name not in _ROLE_LOCALPARTS and name in words:
                    names.add(name)
    return names.pop() if len(names) == 1 else ""


# Role-style mailboxes ("ceo@...", "info@...") are not a first name, so the
# greeting must not invent one ("Hi Ceo") (issue #38).
_ROLE_LOCALPARTS = frozenset(
    "ceo cfo cco coo cto cio ciso info admin support team hr legal compliance finance sales office "
    "contact help noreply no-reply mail hello service services".split()
)


def _first_name(to: str) -> str:
    if "," in to:  # several recipients: no single first name to greet
        return ""
    local = to.split("@")[0].strip()
    if "@" in to and local.lower() in _ROLE_LOCALPARTS:
        return ""
    first = re.split(r"[._\-\s+]+", local)[0] if local else ""
    return first.capitalize() if first else ""


def _you(text: str) -> str:
    text = re.sub(r"\b(her|his|their)\b(?=\s+\w)", "your", text, flags=re.I)
    return re.sub(r"\b(her|him|them)\b", "you", text, flags=re.I)


# --- Body content guarantees (issue #38) ------------------------------------

# Unfilled template placeholders a model leaves in a body: "[Your Name]",
# "[Recipient]", "[Insert details]". Letters/spaces only, so "[1]" survives.
_PLACEHOLDER = re.compile(r"\[\s*[A-Za-z][A-Za-z0-9 '\u2019/.\-]{0,40}\]")
_RESULT_MARKER = "\n\nUse the following earlier result as the content this request refers to"
_RESULT_BLOCK = re.compile(r"\[[a-z]+ result\]\n", re.I)
_RESULT_LABEL = re.compile(r"\[([a-z]+) result\]\n", re.I)
# Passive context the orchestrator appends to a vague subtask.
_CONTEXT_SUFFIX = re.compile(r'\s*\((?:"it" refers to|regarding case)[^\n]*\)\s*$', re.I)
# "email Jane that our meeting is confirmed" / "... saying I resign"
_CONTENT_CLAUSE = re.compile(r"(?<!so )\b(?:(?:that|saying|stating)\s+)+(.+)$", re.I | re.S)
# "... on track? Also who did I send it to?": a second ask to the assistant, not message content (#117)
_ALSO_PART = re.compile(r"(?<=[.!?])\s+(?:and\s+)?(?:also|btw|by the way)\b.*$", re.I | re.S)
_THIRD_PERSON = re.compile(r"\b(she|he|they|she's|he's|they're)\b", re.I)


def _strip_placeholders(body: str) -> str:
    """Remove unfilled "[Your Name]"-style placeholders; a sign-off that
    was only a placeholder is left as the bare closing line."""
    body = _PLACEHOLDER.sub("", body)
    body = re.sub(r"[ \t]+\n", "\n", body)
    body = re.sub(r"\n{3,}", "\n\n", body)
    return body.strip()


# Tracker boilerplate other agents append to their answers ("This is a local
# demo case tracker...", "(Showing 1 of 1 ...)", "Here are all cases in the
# tracker") must not travel into an email body (issue #38). Sentence-level, so
# the real content around it is kept.
_BOILERPLATE_SENTENCE = re.compile(
    r"local demo|not connected to a real|\bShowing\s+(?:all\s+)?\d+\s+of\s+\d+"
    r"|\bHere(?:'s| is| are)\b[^.\n:]{0,40}\b(?:cases?|tracker)\b[^.\n:]{0,30}:?\s*$"
    # #51: a previous composed answer's lead-in ("Regarding your request, here's a comprehensive update:")
    # is chat prose to the user, not part of a message to a recipient.
    r"|^\s*Regarding your (?:request|question)\b[^\n]*:\s*$"
    r"|^\s*Here(?:'s| is)\s+(?:a|an|the)\s+(?:comprehensive|complete|full|detailed)\b[^\n:]*:\s*$",
    re.I,
)


def _scrub_boilerplate(text: str) -> str:
    lines = []
    for line in text.splitlines():
        kept = [s for s in re.split(r"(?<=[.!?)])\s+", line) if s and not _BOILERPLATE_SENTENCE.search(s)]
        lines.append(" ".join(kept))
    out = re.sub(r"\n{3,}", "\n\n", "\n".join(lines))
    return out.strip()


def _split_labeled(request: str):
    """(task text, [(agent label, scrubbed result text)]) - the orchestrator
    appends earlier answers as "[agent result]" blocks after a fixed marker."""
    head, sep, tail = request.partition(_RESULT_MARKER)
    results = []
    if sep:
        # tail = ' (do not ...):\n[agent result]\nTEXT\n\n[agent result]\nTEXT'
        labels = [m.lower() for m in _RESULT_LABEL.findall(tail)]
        blocks = _RESULT_BLOCK.split(tail)[1:]
        results = [(lab, c) for lab, c in ((l, _scrub_boilerplate(b)) for l, b in zip(labels, blocks)) if c]
    return _CONTEXT_SUFFIX.sub("", head).strip(), results


def _split_request(request: str):
    """(task text, [earlier-step result texts])."""
    task, labeled = _split_labeled(request)
    return task, [text for _, text in labeled]


# --- Which attached results the body carries, and how long (issue #127) ------

_NUMBER_WORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6}
_MAX_LINES_CAP = 10


def _selected_results(labeled: list, parsed: dict, user_words: str) -> tuple:
    """#127: the orchestrator attaches EVERY earlier step's answer to an email, but the
    user usually wants one of them ("just the threshold", "the case number"). The parse
    states, before choosing, the user's words that name the content (`content_evidence`)
    and the `content_sources` labels that hold it. The choice is honoured only when the
    quote is in the user's own words and the labels are real; the chosen labels are then
    used alone. A parse that never sent the field (older parse, other model) keeps every
    attached result. A claim code cannot verify, with several results attached, returns
    [] so the body is the model's own text, never a dump of every step. `content_scope`
    "part" (the user wants one fact from the result, "just the case number") also means
    the model's own body."""
    if "content_sources" not in parsed:
        return [t for _, t in labeled], False
    raw = parsed.get("content_sources")
    wanted = {str(x).strip().lower() for x in raw} if isinstance(raw, list) else set()
    chosen = [t for lab, t in labeled if lab in wanted]
    if chosen and quote_in(parsed.get("content_evidence"), user_words):
        if parsed.get("content_scope") == "part":
            return [], True  # only a fact from the result: the model's own body (it saw the result) says it
        return chosen, False
    # A lone result is the body only when it is content: a calendar/case/notification step's confirmation
    # ("I've added a Reminder ...") is never what an unvalidated "send it" refers to (live #127: mailed as the body).
    if len(labeled) == 1 and labeled[0][0] not in _ACTION_LABELS:
        return [t for _, t in labeled], False
    return [], False


_ACTION_LABELS = frozenset({"calendar", "case", "notification"})
_LINES_WORDS = re.compile(r"\b(\d+|one|two|three|four|five|six)\s*(?:-\s*)?(?:lines?|sentences?|bullets?)\b", re.I)


_LINES_CAP = re.compile(
    r"\b(\d+|one|two|three|four|five|six)\s*(?:-\s*)?(?:lines?|sentences?)\s+(?:max(?:imum)?|or\s+(?:less|fewer)|tops|at\s+most)\b"
    r"|\b(?:at\s+most|max(?:imum)?(?:\s+of)?|no\s+more\s+than|keep\s+it\s+to|only)\s+(\d+|one|two|three|four|five|six)\s*(?:lines?|sentences?)\b",
    re.I,
)


def _max_lines(parsed: dict, user_words: str) -> int:
    """#127: "2 lines max". `length_evidence` must be in the user's own words; the number is
    read from that quote in code ("2 lines", "two sentences"). Anything else means no limit."""
    quote = parsed.get("length_evidence")
    m = None
    if isinstance(quote, str) and quote_in(quote, user_words):
        m = _LINES_WORDS.search(quote)
    if not m:
        # the parse left the field empty or paraphrased it, but the user plainly capped the length ("2 lines max")
        m = _LINES_CAP.search(user_words)
    if not m:
        return 0
    word = next(g for g in m.groups() if g).lower()
    n = int(word) if word.isdigit() else _NUMBER_WORDS[word]
    return n if 1 <= n <= _MAX_LINES_CAP else 0


_SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z$\d(\[])")


def _limit_lines(text: str, n: int) -> str:
    """The first n sentences/lines of `text` (code, so a length limit is a guarantee)."""
    units = [u.strip(" -*\u2022") for line in text.splitlines() for u in _SENTENCE_END.split(line)]
    units = [u for u in units if u and not re.match(r"^\[?(?:source|sources|citations?)\b", u, re.I)]
    return "\n".join(units[:n]) if n and len(units) > n else text


_GREETING_LINE = re.compile(r"^\s*(?:hi|hello|hey|dear)\b[^\n]*\n+", re.I)
_CLOSING_TAIL = re.compile(r"\n+\s*(?:best regards|regards|thanks|thank you|sincerely|best|cheers)\b[^\n]*(?:\n[^\n]*)?\s*$", re.I)


def _limit_body(body: str, n: int) -> str:
    """_limit_lines on the message itself, keeping its greeting and sign-off."""
    if not n:
        return body
    head = _GREETING_LINE.match(body)
    core = body[head.end():] if head else body
    tail = _CLOSING_TAIL.search(core)
    closing = core[tail.start():] if tail else ""
    core = core[:tail.start()] if tail else core
    return (head.group(0) if head else "") + _limit_lines(core.strip(), n) + closing


def _drop_subject_clause(content: str, subject: str) -> str:
    """#117: ", subject Sync Time" is an instruction about the subject line, not message text."""
    subject = (subject or "").strip()
    if not content or not subject:
        return content
    pat = r"[,;.]?\s*(?:with\s+)?(?:the\s+)?subject(?:\s+line)?\s*(?:is|:|=)?\s*[\"\u201c'\u2018]?" + re.escape(subject) + r"[\"\u201d'\u2019]?"
    return re.sub(pat, "", content, flags=re.I).strip().rstrip(",;")


def _stated_content(task: str) -> str:
    """The message the user dictated ("... that our meeting is confirmed
    for tomorrow 10am"), in the user's own words, or "" if not dictated
    or it's third-person (needs rewording a model must do)."""
    m = _CONTENT_CLAUSE.search(task)
    if not m:
        return ""
    content = _ALSO_PART.sub("", m.group(1).strip()).strip().rstrip(".!? ")
    if not content or _THIRD_PERSON.search(content) or len(content) > 300:
        return ""
    return _you(content)[0].upper() + _you(content)[1:] + "."


def _words(text) -> set:
    return set(re.findall(r"[a-z0-9]+", _you(str(text or "")).lower()))


def _dictated(stated: str, supplied) -> bool:
    """#127: `_stated_content` takes whatever follows a "that" in the request, but a planner's paraphrase
    ("... summarizing the answer: audit trails that create, modify, or delete records") has such a "that" without
    any dictated message, and the cut-off clause became the whole body. The parse's own `supplied_content` (the
    words it copied from the request that say what the email says) must be that clause, not a longer quote it
    merely ends with. A parse that never sent
    the field keeps the clause."""
    if supplied is None:
        return True
    quote, clause = _words(supplied), _words(stated)
    both = clause & quote
    return bool(clause and quote) and len(both) / len(clause) >= 0.6 and len(both) / len(quote) >= 0.6


def _wrap(body: str, to: str) -> str:
    """Guarantee a greeting and a sign-off around `body`."""
    if not _GREETING.match(body):
        name = _first_name(to)
        body = f"Hi {name},\n\n{body}" if name else f"Hello,\n\n{body}"
    if not _CLOSING.search(body):
        body = f"{body}\n\nBest regards"
    return body


def _bare_followup(body: str, supplied, subject: str, request: str) -> str:
    """#60: when the user gave an email nothing to say beyond a topic ("email
    Jane about the audit results"), the body must not promise results, figures
    or an attachment it does not contain. The parse states, before writing the
    body, the content the user actually supplied (`supplied_content`: a quote
    from the request, or "none"). Present but empty/"none"/not found in the
    user's own words means no content was supplied, so the body is replaced by
    a bare follow-up line about the subject. A missing field (older parse, other
    model) or a quote that is really in the request leaves the body alone."""
    if supplied is None:
        return body
    quote = supplied.strip().strip("\"'") if isinstance(supplied, str) else ""
    if quote and quote.lower() != "none" and quote.lower() in request.lower():
        return body
    topic = (subject or "").strip().rstrip(".").lower()
    return f"I wanted to follow up with you about {topic}." if topic else "I wanted to follow up with you."


def _grounded_body(body: str, to: str, request: str, supplied=None, subject: str = "", parsed=None, original_query: str = "") -> str:
    """The body must carry the real content. Earlier-step results the
    orchestrator attached are the body, but only the ones the user asked for
    (#127), cut to a stated length; a dictated message is used verbatim rather
    than a model's padded paraphrase. Otherwise the model's body, placeholders
    stripped. `parsed` carries the typed content_sources/length fields."""
    parsed = parsed or {}
    task, labeled = _split_labeled(request)
    user_words = f"{task}\n{original_query}"
    limit = _max_lines(parsed, user_words)
    results, part = _selected_results(labeled, parsed, user_words)
    if results:
        content = "\n\n".join(results)
        return _wrap(_limit_lines(content, limit) if limit else content, to)
    stated = "" if part else _drop_subject_clause(_stated_content(task), subject)
    if stated and not _dictated(stated, supplied):
        stated = ""
    if stated:
        return _wrap(_limit_lines(stated, limit) if limit else stated, to)
    # attached earlier results are content the user did not have to restate (the model saw them): no bare follow-up
    body = body if (part or labeled) else _bare_followup(body, supplied, subject, request)
    body = _polish_body(_scrub_boilerplate(_strip_placeholders(_drop_subject_clause(body, subject))), to)
    return _limit_body(body, limit)


def _polish_body(body: str, to: str) -> str:
    """The body must read as a message to the recipient, not the user's
    instruction pasted in. In code: turn a leading 'tell her (that) ...'
    into direct address, and guarantee a greeting and a sign-off."""
    body = (body or "").strip() or "I wanted to follow up with you."
    m = _INSTRUCTION_PREFIX.match(body)
    if m:
        rest = _you(body[m.end():].strip())
        if rest:
            body = rest[0].upper() + rest[1:]
    return _wrap(body, to)


# --- Node functions ---------------------------------------------------------


_ADDRESS = re.compile(r"[\w.+\-]+@[\w\-]+(?:\.[\w\-]+)+")


def _name_tokens(text: str) -> set:
    return {t for t in re.findall(r"[a-z0-9]+", text.lower()) if len(t) > 1}


def _address_matches(name: str, addr: str) -> bool:
    want = _name_tokens(name)
    have = _name_tokens(addr.split("@")[0])
    return bool(want) and (want <= have or (have and have <= want))


def _resolve_one(name: str, request: str, context: str, email_store) -> str:
    """#117: a bare name ("Test Person") becomes a real address only if one in the
    user's request, then the earlier turn, then the mailbox, matches its name
    tokens, and only one does. "" when none or several (never guess)."""
    tiers = [_ADDRESS.findall(request), _ADDRESS.findall(context)]
    if email_store is not None:
        try:
            box = [e[k] for f in VALID_FOLDERS for e in email_store.list_emails(folder=f, limit=10_000) for k in ("from", "to")]
        except StoreUnavailable:
            box = []
        tiers.append([a for x in box for a in _ADDRESS.findall(x)])
    for addrs in tiers:
        found = {a.lower() for a in addrs if a.lower() != DEMO_FROM_ADDRESS and _address_matches(name, a)}
        if len(found) == 1:
            return found.pop()
        if len(found) > 1:
            return ""
    return ""


def _resolve_recipients(to: str, request: str, context: str, email_store) -> tuple:
    """(to with every bare name replaced by its address where one is known, True if
    some name has no address)."""
    out, unresolved = [], False
    for t in (x.strip() for x in to.split(",")):
        if not t:
            continue
        if "@" in t:
            out.append(t)
            continue
        addr = _resolve_one(re.sub(r"\(.*?\)", " ", t), request, context, email_store)
        unresolved = unresolved or not addr
        out.append(addr or t)
    return ", ".join(out), unresolved


def _mailbox_addresses(email_store) -> set:
    if email_store is None:
        return set()
    try:
        box = [e[k] for f in VALID_FOLDERS for e in email_store.list_emails(folder=f, limit=10_000) for k in ("from", "to")]
    except StoreUnavailable:
        return set()
    return {a.lower() for x in box for a in _ADDRESS.findall(x)}


def _split_list(text: str) -> List[str]:
    return [t.strip() for t in re.split(r"[,;]", text or "") if t.strip()]


def _recipient_fields(parsed: dict) -> tuple:
    """(names, addresses) the parse claims for a send. Typed fields come first
    (recipient_name / recipient_address); an older-style reply with only `to`
    is split by whether each item has an "@"."""
    names, addrs = _split_list(parsed.get("recipient_name", "")), _split_list(parsed.get("recipient_address", ""))
    if not names and not addrs:
        for t in _split_list(parsed.get("to", "")):
            (addrs if "@" in t else names).append(t)
    return names, addrs


def _verified_addresses(addrs: List[str], evidence: str, request: str, context: str, email_store) -> List[str]:
    """#117: an address the model claims is kept only if it is written in the
    request, the earlier turn, or the mailbox, and (when the model gave an
    evidence quote) that quote is really in the request/earlier turn. A made-up
    address is dropped, never sent to."""
    if evidence.strip() and not quote_in(evidence, request, context):
        return []
    boxed = None
    out = []
    for a in addrs:
        a = a.strip()
        if not _ADDRESS.fullmatch(a):
            continue
        if quote_in(a, request, context):
            out.append(a)
            continue
        boxed = _mailbox_addresses(email_store) if boxed is None else boxed
        if a.lower() in boxed:
            out.append(a)
    return out


def _resolve_send_recipients(parsed: dict, request: str, context: str, email_store) -> tuple:
    """(to, unresolved_names). Verified addresses are used as written; every
    name that no verified address covers is looked up (request, earlier turn,
    mailbox, one unambiguous match) or reported unresolved so the agent asks."""
    names, claimed = _recipient_fields(parsed)
    addrs = _verified_addresses(claimed, parsed.get("address_evidence", ""), request, context, email_store)
    out, unresolved = list(addrs), []
    for n in names:
        clean = re.sub(r"\(.*?\)", " ", n)
        if any(_address_matches(clean, a) for a in addrs) or (len(names) == 1 and len(addrs) == 1):
            continue
        found = _resolve_one(clean, request, context, email_store)
        if found:
            out.append(found)
        else:
            unresolved.append(n)
    return ", ".join(dict.fromkeys(out)), unresolved


# A request to list/count what the user sent is a read, never a send (#117).
_LIST_CUE = re.compile(r"\b(list|show|display|how many|count|number of)\b", re.I)
_SEND_VERB = re.compile(r"\bsend\b|\bcompose\b|\bdraft\b|\bwrite\s+(?:an?\s+)?(?:email|mail)\b", re.I)
_NUMBER_WORDS = {w: i for i, w in enumerate("zero one two three four five six seven eight nine ten".split())}
_LAST_N = re.compile(r"\b(?:last|latest|recent|most recent|first|top)\s+(\d+|" + "|".join(_NUMBER_WORDS) + r")\b", re.I)


# #115: the parse has no "draft" intent, so the model forced draft requests into
# "send". The mailbox has no Drafts folder, so a draft cue must never send.
_NO_SEND = re.compile(
    r"\b(don'?t|do\s+not|not|never|without|no\s+need\s+to|hold\s+off|instead\s+of|before)\s+(?:\w+\s+){0,2}?send(?:ing)?\b"
    r"|\bunsent\b|\bnot\s+yet\b|\bfor\s+(?:my|me\s+to)\s+(?:review|check|look)",
    re.I,
)
_DRAFT_WORD = re.compile(
    r"^\W*(?:(?:please|can\s+you|could\s+you|pls)\s+)*(?:draft|prepare|write\s+up|put\s+together)\b"
    r"|\b(?:draft|prepare|write\s+up|put\s+together)\s+(?:up\s+)?(?:an?\s+|the\s+|me\s+an?\s+)?(?:\w+\s+)?(?:e-?mail|mail|message|note|reply|response)\b"
    r"|\ba\s+draft\b|\bdraft\s+(?:e-?mail|reply|message)\b",
    re.I,
)
_EXPLICIT_SEND = re.compile(r"^\s*(?:please\s+)?send\b|\b(?:and|then|&)\s+(?:also\s+)?send\b", re.I)


_NOT_A_NEGATION = re.compile(r"\b(?:forget|fail|hesitate|neglect|delay|wait)\b", re.I)


def _is_draft_request(request: str) -> bool:
    """Backstop only (fail closed): the parse's typed draft_evidence is the main
    signal. "don't forget to send" asks FOR a send, so it is not a no-send cue."""
    for m in _NO_SEND.finditer(request):
        if not _NOT_A_NEGATION.search(m.group(0)):
            return True
    return bool(_DRAFT_WORD.search(request) and not _EXPLICIT_SEND.search(request))


def _wants_draft(parsed: dict, request: str) -> bool:
    """#115: draft if the parse quotes words from the request that say not to send
    (typed draft_evidence, checked in code against the request) or the keyword
    backstop says so. Fail closed: either one stops the send."""
    ev = parsed.get("draft_evidence", "")
    return quote_in(ev, request) or _is_draft_request(request)


def _is_sent_listing(request: str) -> bool:
    return bool(_LIST_CUE.search(request) and _SENT_CUE.search(request) and not _SEND_VERB.search(request))


def _requested_count(request: str) -> int:
    m = _LAST_N.search(request)
    if not m:
        return 0
    tok = m.group(1).lower()
    n = int(tok) if tok.isdigit() else _NUMBER_WORDS[tok]
    return max(0, min(n, 50))


def _recipient_supported(to, request: str, context: str) -> bool:
    """#30: with an earlier turn in the prompt, a recipient must be words the
    user or that turn actually wrote (an address, or just its name part)."""
    to = to if isinstance(to, str) else ""
    return all(  # several recipients (joined with ", "): each one must be supported
        quote_in(t, request, context) or quote_in(t.split("@")[0], request, context)
        for t in (x.strip() for x in to.split(",")) if t
    ) and bool(to.strip())


_TEXT_FIELDS = ("to", "subject", "body", "query", "folder", "party", "direction",
               "draft_evidence", "address_evidence", "recipient_name", "recipient_address", "content_evidence", "length_evidence", "content_scope")
# supplied_content and earlier_email are already type-checked where they are used.


def _coerce_text_fields(parsed: dict) -> None:
    """Parse fields are meant to be strings, but a model can return a list
    (several recipients, a body split into paragraphs, keywords) or a number
    or null. Later code calls .strip()/.split() on them, so make each one a
    string here, in code: lists of strings are joined (recipients with ", ",
    body with a blank line, the rest with a space), null becomes "", anything
    else that is not text (dict, nested list, number) is malformed and raises
    ValueError, which the caller turns into the static parse-error answer."""
    for key in _TEXT_FIELDS:
        if key not in parsed:
            continue
        val = parsed[key]
        if val is None:
            parsed[key] = ""
        elif isinstance(val, list):
            if not all(isinstance(v, str) for v in val):
                raise ValueError(f"malformed {key!r} in parse result: {val!r}")
            sep = ", " if key in ("to", "recipient_name", "recipient_address") else "\n\n" if key == "body" else " "
            parsed[key] = sep.join(v.strip() for v in val if v.strip())
        elif not isinstance(val, str):
            raise ValueError(f"malformed {key!r} in parse result: {val!r}")


def _parse_chat(llm, request: str, message: str) -> str:
    """The parse call. When the orchestrator attached earlier results to the request, the
    model reads them, thinks, and may copy a body from them; the default output cap then
    truncates the JSON (issues #127/#128: stop_reason max_tokens, nothing sent). Only
    that case gets the larger cap, and only from a provider whose chat() accepts one."""
    if _RESULT_MARKER in request:
        try:
            takes_cap = "max_tokens" in inspect.signature(llm.chat).parameters
        except (TypeError, ValueError):
            takes_cap = False
        if takes_cap:
            return llm.chat(PARSE_REQUEST_SYSTEM_PROMPT, message, max_tokens=MAX_TOKENS_LONG_CONTEXT)
    return llm.chat(PARSE_REQUEST_SYSTEM_PROMPT, message)


def parse_request_node(state: EmailState, *, llm: Chatter, email_store=None) -> dict:
    context = state.get("context") or ""
    try:
        raw = _parse_chat(llm, state["request"], build_parse_request_message(state["request"], context))
        parsed = json.loads(raw)
        if not isinstance(parsed, dict):
            raise ValueError(f"malformed parse result: {parsed!r}")
        _coerce_text_fields(parsed)
        if parsed.get("intent") in ("none", "send", "list", None) and _is_sent_listing(state["request"]):
            # #117: "how many emails did I send, list the last 3" is a read of Sent
            parsed.update({"intent": "list", "folder": "sent", "to": "", "body": ""})
            parsed["limit"] = _requested_count(state["request"])
        if parsed.get("intent") not in VALID_INTENTS | {"draft"}:
            raise ValueError(f"malformed parse result: {parsed!r}")
        if parsed["intent"] in ("send", "draft") and _wants_draft(parsed, state["request"]):
            parsed = {"intent": "unavailable", "kind": "draft_unsupported", "error": "draft requested; drafts are not supported, not sending"}
            return {"parsed": parsed, "trace": _log(state, "EmailOrchestrator", f"parse blocked ({parsed['error']})")}
        if parsed["intent"] == "draft":
            parsed["intent"] = "send"  # a draft claim with no quote from the request is ignored (#115)
        if parsed["intent"] == "send":
            names, claimed = _recipient_fields(parsed)
            if not names and not claimed:
                parsed = {"intent": "unavailable", "kind": "missing_recipient", "error": f"'send' request named no recipient: {parsed!r}"}
                return {"parsed": parsed, "trace": _log(state, "EmailOrchestrator", f"parse failed ({parsed['error']})")}
            if context and not _recipient_supported(", ".join(names + claimed), state["request"], context):
                raise ValueError(f"recipient {names + claimed!r} is in neither the request nor the earlier conversation")
            to, unresolved = _resolve_send_recipients(parsed, state["request"], context, email_store)
            if unresolved or not to:
                # #117: never send to a bare name or an address the text does not support; ask
                who = ", ".join(unresolved) or ", ".join(names + claimed)
                parsed = {"intent": "unavailable", "kind": "missing_address", "error": f"no verified address for {who!r}", "name": who}
                return {"parsed": parsed, "trace": _log(state, "EmailOrchestrator", f"parse failed ({parsed['error']})")}
            parsed["to"] = to
    except (BedrockUnavailable, GroqUnavailable, OpenAIUnavailable, AnthropicUnavailable, ValueError, json.JSONDecodeError) as exc:
        # Nothing structured to route on — covers both "the LLM call
        # itself failed" and "it returned something we can't act on."
        # Same "don't let a bad parse guess further downstream"
        # principle as calendar_agent.py's parse_request_node.
        parsed = {"intent": "unavailable", "error": str(exc)}
        trace = _log(state, "EmailOrchestrator", f"parse failed ({exc})")
        return {"parsed": parsed, "trace": trace}

    # #30: words of the request that point at an email already shown. Only the
    # request's own words count as a pointer.
    pointer = parsed.pop("earlier_email", "")
    pointer = pointer.strip() if isinstance(pointer, str) and quote_in(pointer, state["request"]) else ""
    parsed.setdefault("to", "")
    parsed.setdefault("subject", "")
    parsed.setdefault("body", "")
    parsed.setdefault("query", "")
    folder = parsed.get("folder") or "inbox"
    parsed["folder"] = folder if folder in VALID_FOLDERS else "inbox"
    if parsed["intent"] in ("search", "list"):
        parsed["folder"] = _infer_folder(state["request"], parsed["folder"])
    if parsed["intent"] == "search":
        parsed["party"], parsed["direction"] = _validated_party(parsed, state["request"], context)
        req = state["request"]
        if pointer and parsed["party"]:
            q = parsed["query"].strip().lower()
            if q and (q in pointer.lower() or pointer.lower() in q):
                parsed["query"] = ""  # "that last one" points at an email, it is not a search word
        named = _SENT_FOLDER_CUE.search(req) or _INBOX_CUE.search(req) or _SENT_CUE.search(req)
        if parsed["party"]:
            q = parsed["query"].strip().lower()
            if q and (q in parsed["party"].lower() or parsed["party"].lower() in q):
                parsed["query"] = ""  # the party is not also a content keyword
            # A search about a person/address spans both folders unless the
            # user named one ("from X" alone means received; "from or to X"
            # means either) - folder is "all" (#33).
            if not named:
                parsed["folder"] = "all"
            elif parsed["folder"] == "inbox" and parsed["direction"] == "to":
                # The inbox only holds mail addressed to the user, so mail "to"
                # someone else can never be there (#30: a rewritten "search my
                # inbox for emails to Jane" found nothing).
                parsed["folder"] = "all"
        else:
            if not parsed["query"].strip():
                parsed["query"] = " ".join(_keywords(state["request"]))
            # "inbox" may be only the parse's default, not something the user
            # said: if the inbox has nothing, search_emails_node tries both (#30).
            parsed["folder_defaulted"] = not named and parsed["folder"] == "inbox"
            # "who sent the last one?" with no person named: the user points at an
            # email already shown, so a keyword search for "sent" is the wrong tool.
            parsed["earlier_pointer"] = pointer
    if parsed["intent"] == "send":
        parsed["body"] = _grounded_body(
            parsed["body"], parsed["to"], state["request"], parsed.get("supplied_content"), parsed.get("subject", ""),
            parsed, state.get("original_query", ""),
        )
    trace = _log(state, "EmailOrchestrator", f"parsed -> {parsed}")
    return {"parsed": parsed, "trace": trace}


def route_after_parse(state: EmailState) -> str:
    intent = state["parsed"].get("intent")
    if intent in VALID_INTENTS:
        return intent
    return "parse_error"


def parse_error_node(state: EmailState) -> dict:
    error = state["parsed"].get("error", "unknown")
    # The raw parse error goes to the trace only, not the user-facing answer.
    if state["parsed"].get("kind") == "draft_unsupported":
        answer = (
            "You asked for a draft, but this mailbox has no Drafts folder, so I can't save one. "
            "Nothing was sent and nothing was saved. If you want it sent, ask me to send it "
            "and say who it goes to and what it should say."
        )
    elif state["parsed"].get("kind") == "missing_recipient":
        answer = "Who should I send this to? Tell me the recipient's name or email address and I'll send it."
    elif state["parsed"].get("kind") == "missing_address":
        answer = (
            f"I don't have an email address for {state['parsed'].get('name') or 'that recipient'}, so I haven't sent anything. "
            "What address should I use?"
        )
    else:
        answer = (
            "I couldn't understand that email request well enough to act on it. "
            "Could you rephrase it, naming a recipient for a send request?"
        )
    trace = _log(state, "EmailSummarizer", f"parse error ({error}) — static fallback answer")
    return {"answer": answer, "status": STATUS_FAILED, "trace": trace}


def store_error_node(state: EmailState) -> dict:
    # Mirrors calendar_agent.py's store_error_node: a store failure
    # means there's nothing structured left to synthesize a reply from,
    # so go straight to a static answer rather than attempting the
    # synthesize LLM call.
    error = state["result"].get("error", "unknown")
    answer = (
        "I couldn't reach the local mailbox store, so I can't send or look up email right now "
        f"(reason: {error}). Please try again in a moment."
    )
    trace = _log(state, "EmailSummarizer", "mailbox store error — static fallback answer")
    return {"answer": answer, "status": STATUS_FAILED, "trace": trace}


def route_after_store_op(state: EmailState) -> str:
    return "store_error" if "error" in state["result"] else "synthesize"


def send_email_node(state: EmailState, *, email_store: EmailStore) -> dict:
    parsed = state["parsed"]
    try:
        email = email_store.create_email(
            "sent", parsed["to"], DEMO_FROM_ADDRESS, parsed["subject"], parsed["body"]
        )
    except StoreUnavailable as exc:
        trace = _log(state, "EmailSummarizer", f"mailbox store unavailable ({exc})")
        return {"result": {"error": str(exc)}, "trace": trace}
    trace = _log(state, "EmailSummarizer", f"sent email: {email}")
    return {"result": {"sent_email": email}, "trace": trace}


def search_emails_node(state: EmailState, *, email_store: EmailStore) -> dict:
    parsed = state["parsed"]
    folder = parsed["folder"]
    try:
        args = (parsed["query"], state.get("request", ""))
        extra = (parsed.get("party", ""), parsed.get("direction", "either"))
        emails = _search_with_fallback(email_store, *args, None if folder == "all" else folder, *extra)
        if not emails and parsed.get("earlier_pointer"):
            # The words that matched nothing are not what the user is after; show the
            # newest mail so the reply can answer about "the last one" (#106).
            person = _context_party(email_store, state.get("context") or "")
            if person:
                # "that last one" after "show me the emails to Jane": the last of her mail.
                emails = email_store.search_emails("", folder=None, party=person)
                folder, parsed = "all", {**parsed, "query": "", "party": person, "direction": "either"}
            else:
                folder = "sent" if folder == "sent" else "inbox"
                emails = email_store.list_emails(folder=folder)
                parsed = {**parsed, "query": ""}
        elif not emails and parsed.get("folder_defaulted"):
            # Nova Micro often leaves a name in `query` with no `party` and the
            # default folder "inbox"; the mail the user means is in sent (#30).
            emails = _search_with_fallback(email_store, *args, None, *extra)
            if emails:
                folder = "all"
    except StoreUnavailable as exc:
        trace = _log(state, "EmailRetriever", f"mailbox store unavailable ({exc})")
        return {"result": {"error": str(exc)}, "trace": trace}
    label = parsed["query"] or parsed.get("party", "")
    trace = _log(state, "EmailRetriever", f"found {len(emails)} email(s) matching {label!r}")
    result = {"query": parsed["query"], "folder": folder, "emails": emails}
    if parsed.get("earlier_pointer") and not parsed["query"]:
        result.pop("query")  # a plain listing of the folder, not a keyword search
    if parsed.get("party"):
        result["party"], result["direction"] = parsed["party"], parsed["direction"]
    return {"result": result, "trace": trace}


def list_emails_node(state: EmailState, *, email_store: EmailStore) -> dict:
    parsed = state["parsed"]
    try:
        every = email_store.list_emails(folder=parsed["folder"], limit=10_000)
    except StoreUnavailable as exc:
        trace = _log(state, "EmailRetriever", f"mailbox store unavailable ({exc})")
        return {"result": {"error": str(exc)}, "trace": trace}
    emails = every[: parsed.get("limit") or 10]
    trace = _log(state, "EmailRetriever", f"found {len(every)} email(s) in {parsed['folder']}")
    return {"result": {"folder": parsed["folder"], "emails": emails, "total": len(every)}, "trace": trace}


def _template_draft(state: EmailState) -> str:
    """Non-LLM fallback — branches on which structured result field is
    present, same "render the structured data directly" pattern as
    calendar_agent.py's/research_agent.py's own _template_draft."""
    result = state.get("result", {})
    lines = []
    if "sent_email" in result:
        e = result["sent_email"]
        lines.append(f"Sent '{e['subject']}' to {e['to']}. Here is exactly what was sent:\n\n{e['body']}")
    elif "emails" in result:
        folder = "any folder" if result["folder"] == "all" else result["folder"]
        if not result["emails"]:
            if "query" in result:
                lines.append(f"No emails in {folder} matching '{result['query'] or result.get('party', '')}'.")
            else:
                lines.append(f"No emails in {folder}.")
        else:
            total = result.get("total")
            count = f" ({total} in total, showing {len(result['emails'])})" if total is not None else ""
            lines.append(f"Emails in {folder}{count}:")
            for e in result["emails"]:
                lines.append(f"  • [{e['timestamp']}] {e['subject']} (from {e['from']} to {e['to']})")
    else:
        lines.append("Nothing to report.")
    lines.append("(Local demo mailbox — not connected to a real email account.)")
    return "\n".join(lines)


_RE_PREFIX = re.compile(r"^\s*re:\s*", re.I)


def _faithful_subject(answer: str, subject: str) -> str:
    """#48: a reply goes out as "Re: X"; a summary that calls it "X" misstates the
    subject line. Where the answer names the subject without its "Re:", restore
    it (code, not prompt)."""
    if not _RE_PREFIX.match(subject) or subject.lower() in answer.lower():
        return answer
    bare = _RE_PREFIX.sub("", subject).strip()
    if not bare:
        return answer
    return re.sub(re.escape(bare), lambda _m: subject, answer, flags=re.I)


_COUNT_CLAIM = re.compile(r"\b(\d+)(\s+(?:emails?|messages?)\b[^.\n]{0,30}\b(?:in total|total|altogether)\b)", re.I)


_TOTAL_OF = re.compile(r"(\btotal(?:\s+of|:)\s+)\d+(?=\s+(?:emails?|messages?)\b)", re.I)


def _true_count(result: dict):
    emails = result.get("emails")
    if not isinstance(emails, list):
        return None
    total = result.get("total")
    return total if isinstance(total, int) and not isinstance(total, bool) else len(emails)


def _fix_count(answer: str, result: dict) -> str:
    """#117: "That makes 7 emails in total" under a list of 9. The count comes from the
    mailbox result (code); a stated total that disagrees with it is replaced."""
    true = _true_count(result)
    if true is None:
        return answer
    answer = _COUNT_CLAIM.sub(lambda m: f"{true}{m.group(2)}", answer)
    return _TOTAL_OF.sub(lambda m: f"{m.group(1)}{true}", answer)


def synthesize_node(state: EmailState, *, llm: Chatter) -> dict:
    try:
        answer = llm.chat(EMAIL_SYNTHESIS_SYSTEM_PROMPT, build_synthesis_message(state["parsed"], state["result"], state["request"]))
        trace = _log(state, "EmailSummarizer", f"generated via {llm.model_id}")
        answer = _fix_count(_strip_prose_placeholders(answer), state["result"])
        sent = state["result"].get("sent_email")
        if sent:
            answer = _faithful_subject(answer, sent["subject"])
        if sent and sent["to"].lower() not in answer.lower():
            # #117: the real address(es), not a bare name, are always shown (also answers "who did I send it to")
            answer = f"{answer}\n\nSent to: {sent['to']}"
        if sent and sent["body"] not in answer:
            # Guarantee: the user always sees what actually went out.
            answer = f"{answer}\n\nMessage sent:\n{sent['body']}"
    except ChatterUnavailable as exc:
        answer = _template_draft(state)
        trace = _log(state, "EmailSummarizer", f"LLM unavailable ({exc}); using template fallback")
    return {"answer": answer, "trace": trace}


class EmailAgentGraph:
    def __init__(self, llm: Optional[Chatter] = None, email_store: Optional[EmailStore] = None):
        self.llm = llm or _default_llm()
        self.email_store = email_store or EmailStore()
        self.langfuse_handler = _get_langfuse_handler()
        self.app = self._build_graph()

    def _build_graph(self):
        graph = StateGraph(EmailState)
        graph.add_node("parse_request", lambda s: parse_request_node(s, llm=self.llm, email_store=self.email_store))
        graph.add_node("parse_error", parse_error_node)
        graph.add_node("store_error", store_error_node)
        graph.add_node("send", lambda s: send_email_node(s, email_store=self.email_store))
        graph.add_node("search", lambda s: search_emails_node(s, email_store=self.email_store))
        graph.add_node("list", lambda s: list_emails_node(s, email_store=self.email_store))
        graph.add_node("synthesize", lambda s: synthesize_node(s, llm=self.llm))

        graph.set_entry_point("parse_request")
        graph.add_conditional_edges(
            "parse_request",
            route_after_parse,
            {"send": "send", "search": "search", "list": "list", "parse_error": "parse_error"},
        )
        graph.add_edge("parse_error", END)
        graph.add_edge("store_error", END)
        graph.add_conditional_edges("send", route_after_store_op, {"synthesize": "synthesize", "store_error": "store_error"})
        graph.add_conditional_edges("search", route_after_store_op, {"synthesize": "synthesize", "store_error": "store_error"})
        graph.add_conditional_edges("list", route_after_store_op, {"synthesize": "synthesize", "store_error": "store_error"})
        graph.add_edge("synthesize", END)
        return graph.compile()

    def handle(self, request: str, context: str = "", original_query: str = "") -> SimpleNamespace:
        """`context` is the one earlier chat turn as plain text (#30), used only
        to resolve what a follow-up refers to; nothing is stored."""
        with _traced_invocation(
            self.langfuse_handler, "EmailAgentGraph", ["email"], {"request": request}
        ) as (config, set_answer):
            final_state = self.app.invoke({"request": request, "context": context or "", "original_query": original_query or "", "trace": []}, config=config)
            set_answer(final_state.get("answer"))
        return SimpleNamespace(**{"status": STATUS_OK, **final_state})


if __name__ == "__main__":
    agent = EmailAgentGraph()
    result = agent.handle("send Jane an email about the Q3 numbers")
    print("\n".join(result.trace))
    print("\n--- ANSWER ---\n")
    print(result.answer)
