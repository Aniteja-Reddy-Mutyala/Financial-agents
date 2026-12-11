"""Issue #35: typed "none" parts of a plan (greetings/thanks and off-topic parts).

The Planner used to say only "none" for a message with no agent to run, and
"none" swallowed the whole plan, so "hi" read like an error and a mixed message
("GDPR fines, and also a pasta recipe") lost its legitimate half. Now the
Planner states, per none part, an exact QUOTE of the user's words (written
first) and a KIND (`greeting_or_thanks` | `out_of_scope`). This module only
VALIDATES what the Planner said; the shared rules for both planner paths
(free-text and USE_STRUCTURED_PLAN) live here:

  - a typed part counts only when its kind is known AND its quote is really in
    the user's own message (whitespace/case-insensitive substring);
  - a typed (validated) none part never removes a real subtask: the in-scope
    half is always dispatched, the off-topic half is declined politely;
  - an untyped, malformed or invented-quote none part keeps today's behaviour
    (the none plan wins, the user is asked to rephrase). Nothing here raises.
"""
import re

GREETING = "greeting_or_thanks"
OUT_OF_SCOPE = "out_of_scope"
NONE_KINDS = frozenset({GREETING, OUT_OF_SCOPE})

# A greeting-only reply is trusted only when the quoted words are most of the
# message, so a planner that quotes "hi" out of "hi, what is the CTR limit?"
# cannot make the reply swallow the question.
MIN_GREETING_COVERAGE = 0.7

GREETING_REPLY_TEMPLATE = (
    "Hello, happy to help. I can help with {roster} requests. What would you like to do?"
)


def _norm(text) -> str:
    return " ".join(str(text or "").casefold().split())


def _alnum_len(text) -> int:
    return len(re.sub(r"[\W_]+", "", str(text or ""), flags=re.UNICODE))


_GREETING_WORDS = frozenset(
    "hi hello hey hiya howdy yo greetings morning afternoon evening thanks thank cheers appreciated "
    "appreciate bye goodbye regards".split()
)


def _is_greeting_words(quote) -> bool:
    """A short quote (up to 2 words, any language: "hola") may be a greeting; a longer
    one needs at least one greeting/thanks word, so a request the planner mis-typed as
    greeting_or_thanks ("tell me a joke") is declined, not dropped silently."""
    words = re.findall(r"\w+", str(quote or "").casefold())
    return len(words) <= 2 or any(w in _GREETING_WORDS for w in words)


# Issue #35: "translate thank you into French" / "say thanks in Japanese" mention a greeting
# but ask for language help. A greeting quote is a greeting only when the clause it sits in
# has no such verb; otherwise the part is off-topic and the whole clause is the quote.
_LANGUAGE_VERBS = frozenset(
    "translate translation say repeat spell pronounce write type sing word phrase mean means meaning".split()
)


def _clause_around(quote, user_text) -> str:
    """The comma/sentence-delimited clause of `user_text` holding `quote` (the user's
    own words), or "". Never raises."""
    try:
        text = " ".join(str(user_text or "").split())
        q = _norm(quote)
        at = text.casefold().find(q)
        if at < 0:
            return ""
        start = max([text.rfind(c, 0, at) for c in ",.!?;"] + [-1]) + 1
        ends = [i for i in (text.find(c, at + len(q)) for c in ",.!?;") if i >= 0]
        return text[start:min(ends) if ends else len(text)].strip()
    except Exception:
        return ""


def _is_language_help(clause) -> bool:
    return any(w in _LANGUAGE_VERBS for w in re.findall(r"\w+", str(clause or "").casefold()))


def repair_none_part(kind, quote, reason, user_text) -> dict:
    """{"kind", "quote", "reason"} for one none part. `kind` is None unless it is
    a known kind AND `quote` is a substring of `user_text`; the quote is then the
    user's own text (taken from the message, not the model's copy). Never raises."""
    try:
        kind = str(kind or "").strip().lower()
        quote = " ".join(str(quote or "").split())
        part = {"kind": None, "quote": "", "reason": str(reason or "").strip()}
        if kind in NONE_KINDS and quote and _norm(quote) in _norm(user_text):
            if kind == GREETING:
                clause = _clause_around(quote, user_text)
                if _is_language_help(clause) or _is_language_help(quote):
                    kind, quote = OUT_OF_SCOPE, clause or quote  # language help; the greeting is only its object
            if kind == GREETING and not _is_greeting_words(quote):
                kind = OUT_OF_SCOPE  # "tell me a joke" is not a greeting: it must be declined, not dropped silently
            part["kind"] = kind
            part["quote"] = quote
        return part
    except Exception:
        return {"kind": None, "quote": "", "reason": ""}


# Issue #89: "tell me about yourself" / "who are you" is a question ABOUT this
# assistant, so it belongs to the Help agent, not to a clarification. A weaker
# planner filed it under "none". The Planner may now tag such a part as a third
# none kind, `about_assistant`, with an exact quote; this is not a none part at
# all once validated: code turns it into a help subtask holding the user's quote.
ABOUT_ASSISTANT = "about_assistant"


def about_assistant_subtask(kind, quote, user_text, available_agents) -> dict | None:
    """{"agent": "help", "task": <the user's own quote>} when `kind` is
    about_assistant, the quote is really in `user_text` and the help agent exists;
    else None (the part then goes through repair_none_part as before). Never raises."""
    try:
        if str(kind or "").strip().lower() != ABOUT_ASSISTANT or "help" not in available_agents:
            return None
        quote = " ".join(str(quote or "").split())
        if quote and _norm(quote) in _norm(user_text):
            return {"agent": "help", "task": quote}
    except Exception:
        pass
    return None


def typed(parts) -> bool:
    """True when every none part is typed+validated (so none may not swallow real subtasks)."""
    return bool(parts) and all(p.get("kind") in NONE_KINDS for p in parts)


def declined_parts(parts) -> list:
    """The validated out-of-scope parts, as [{"quote": str}], for the decline note."""
    return [{"quote": p["quote"]} for p in parts if p.get("kind") == OUT_OF_SCOPE and p.get("quote")]


def none_plan_task(parts, fallback_reason: str = "") -> dict:
    """The sole-none subtask for these parts. Carries `none_kind`/`quote` only
    when the plan is a validated greeting (the quotes cover most of the message
    is checked by `greeting_covers`, at the point of use), else a plain none."""
    reason = next((p["reason"] for p in parts if p.get("reason")), "") or fallback_reason or "not a request for any available agent"
    task = {"agent": "none", "task": reason}
    kinds = {p.get("kind") for p in parts}
    if kinds == {GREETING}:
        task["none_kind"] = GREETING
        task["quote"] = " ".join(p["quote"] for p in parts)
    elif kinds == {OUT_OF_SCOPE} or kinds == {GREETING, OUT_OF_SCOPE}:
        # "hi, tell me a joke": the Planner writes a greeting line AND an out_of_scope line. Nothing real is left to
        # run, and the greeting is not a reason to hide that the rest was declined: reply with the decline, quoting
        # only the off-topic words (the greeting words are not a request).
        task["none_kind"] = OUT_OF_SCOPE
        task["quote"] = " ".join(p["quote"] for p in parts if p.get("kind") == OUT_OF_SCOPE)
    return task


def greeting_covers(subtask, user_text) -> bool:
    """True when this none subtask is a validated greeting whose quote is at least
    MIN_GREETING_COVERAGE of the user's message (letters and digits)."""
    try:
        if subtask.get("none_kind") != GREETING:
            return False
        total = _alnum_len(user_text)
        return total > 0 and _alnum_len(subtask.get("quote")) / total >= MIN_GREETING_COVERAGE
    except Exception:
        return False


def greeting_reply(roster: str) -> str:
    return GREETING_REPLY_TEMPLATE.format(roster=roster)


def decline_note(parts) -> str:
    """Polite note appended to an answer that covered the rest of the request."""
    quotes = [p["quote"] for p in parts if p.get("quote")]
    if not quotes:
        return ""
    listed = "; ".join(f'"{q}"' for q in quotes)
    return f"I can't help with this part of your request, it is outside what this assistant covers: {listed}."


def declined_only_reply(parts, roster: str) -> str:
    """Reply when the whole message is off-topic (a validated out-of-scope quote)."""
    quotes = [p["quote"] for p in parts if p.get("quote")]
    listed = "; ".join(f'"{q}"' for q in quotes)
    return f"I can't help with that ({listed}), it is outside what this assistant covers. I can help with {roster} requests."


def part_is_declined(part: str, declined) -> bool:
    """True when `part` (a clause of the user's message) is, or sits inside, a declined quote."""
    p = _norm(part)
    return bool(p) and any(_norm(d.get("quote")) and (_norm(d["quote"]) in p or p in _norm(d["quote"])) for d in declined or [])


DECLINED_MARKER = "(an off-topic part, already declined separately; it needs no agent)"


def mark_declined(query: str, declined) -> str:
    """`query` with each declined quote replaced by DECLINED_MARKER (whitespace/case-
    insensitive), so a reviewer of the plan knows that part is accounted for and does
    not ask for it to be routed. If a quote cannot be found verbatim the query is
    returned as it was. Never raises."""
    try:
        out = query
        for d in declined or []:
            words = str(d.get("quote") or "").split()
            if words:
                out = re.sub(r"\s+".join(re.escape(w) for w in words), lambda _m: DECLINED_MARKER, out, count=1, flags=re.IGNORECASE)
        return " ".join(out.split()) or query
    except Exception:
        return query


def append_note(answer: str, note: str) -> str:
    """Append `note` to `answer`, but ahead of a trailing "Citations:" footer when there
    is one (the Streamlit page cuts everything after the last "\\n\\nCitations:" for a
    single-agent answer, which would silently drop a note placed after it)."""
    head, sep, tail = str(answer).rpartition("\n\nCitations:")
    if sep:
        return f"{head}\n\n{note}{sep}{tail}"
    return f"{answer}\n\n{note}"


_STOP = frozenset("a an the of to for on in at by with and or is are was were be do does did what whats who whom how when where which why me my us our you your i it its this that these those please can could would should tell give show find look up about also then".split())


def _content_words(text) -> set:
    return {w for w in re.findall(r"[a-z0-9]+", str(text or "").casefold()) if w not in _STOP}


def drop_declared_subtasks(subtasks, declined, none_agent="none"):
    """Issue #35: a Planner that DECLARES a part as off-topic and also sends the same
    part to an agent has contradicted itself, and the off-topic part got answered
    (e.g. "who won the world cup" -> research). Drop each real subtask whose words
    contain every content word of a declined quote (the quote needs 2+ such words so
    a one-word quote cannot match broadly). Never removes the last real subtask (an
    empty plan would fall back to compliance with the whole query). Returns
    (subtasks, dropped). Never raises."""
    try:
        quotes = [w for w in (_content_words(d.get("quote")) for d in declined or []) if len(w) >= 2]
        real = [s for s in subtasks if s.get("agent") != none_agent]
        if not quotes or len(real) < 2:
            return subtasks, []
        dropped = [s for s in real if any(q <= _content_words(s.get("task")) for q in quotes)]
        if not dropped or len(dropped) >= len(real):
            return subtasks, []
        return [s for s in subtasks if not any(s is d for d in dropped)], dropped
    except Exception:
        return subtasks, []
