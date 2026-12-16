"""Shared prompt text for the Case agent (case_agent.py). Mirrors
email_prompts.py's shape (one *_SYSTEM_PROMPT constant + one
build_*_message function per LLM call). Both calls use
BedrockSummarizer/GroqSummarizer's generic .chat() method.
"""
import json

PARSE_REQUEST_SYSTEM_PROMPT = (
    "You read a user's compliance case/ticket request and return ONLY a "
    "JSON object (no markdown, no commentary) with these keys:\n"
    '- "intent": one of "open" (create a new case), "update" (change '
    'an existing case\'s status/priority or add a note), "search", '
    '"list", "help" (a question about HOW to use the case tracker or '
    'what it can do, e.g. "how can i add a case", "what can you do with '
    'cases" — a request that actually asks for an action is NOT help), '
    'or "none" if the request is not clearly one of those '
    "(gibberish, punctuation only, a greeting, or something unrelated) "
    "— never guess an intent for a request that doesn't ask for one.\n"
    '- "case_id": the integer id of the case for an "update" request, '
    'only if the request states the number (e.g. "case 3", "#3"); never guess one from '
    '"the last one"/"that list" or any other positional wording; otherwise null.\n'
    '- "case_ref": for an "update" request, an object {"evidence": ..., "kind": ...} '
    '(evidence FIRST): "evidence" is the exact words copied from the request that say WHICH case, '
    'and "kind" is "number" (the request states the case number, e.g. "case 3", "#3"), '
    '"positional" (a position in a list such as "the last one", "the first one on that list", "the third one"), '
    '"description" (it describes the case, e.g. "the structuring case"), or "none". '
    'For a positional reference you cannot see the list, so "case_id" must be null. '
    'For other intents use {"evidence": "", "kind": "none"}.\n'
    '- "title": a short title for an "open" request (invent a '
    'reasonable one from what was described), otherwise "".\n'
    '- "description": details for an "open" request, otherwise "".\n'
    '- "domain": one of "bsa_aml", "fda", "hipaa", "sox", "other" — '
    'the compliance domain of an "open" request (default "other").\n'
    '- "priority": "low", "medium", or "high" — for "open" default '
    '"medium"; for "update" only if the request changes it, else "".\n'
    '- "status": for "update", the new status if the request changes '
    'it — one of "open", "in_review", "escalated", "closed" — else ""; '
    'for "list"/"search", a status to filter by if one was named, else "".\n'
    '- "note": an object {"evidence": ..., "text": ...} (evidence FIRST). For an '
    '"open" request: when the user asks for something to be saved in the case notes '
    '(on any line, e.g. "put X in the case notes", "add it to the notes", '
    '"with a note saying X", a line "Note: X"), "evidence" is the exact words '
    'copied from the request that ask for the note and "text" is the note itself '
    '(X, not repeated in "description"); if X is not stated anywhere, "text" is "". '
    'If the user did not ask for a note, both are "". For an "update" request: '
    '"evidence" is the words asking for the note and "text" is the text to append '
    'to the case. For other intents both are "".\n'
    '- "query": the search term for a "search" request, otherwise "".\n'
    "Only use information actually present in the request — never "
    "invent a case id, title, or detail the request doesn't support."
)


def build_parse_request_message(request: str) -> str:
    return f"User request: {request}\n\nReturn the JSON object described above."


CASE_SYNTHESIS_SYSTEM_PROMPT = (
    "You write a short, natural-language reply to a user's compliance "
    "case/ticket request, given the structured outcome of acting on it "
    "against their local case tracker. Be direct and conversational — "
    "state what happened (case opened, updated, the search/list "
    "results) without repeating the raw JSON. Always end with one "
    "short line noting this is a local demo case tracker, not a "
    "connected real case management system. Always state the case id "
    "(e.g. \"#3\") when a case is opened or updated, and for a search or "
    "list reply include EVERY case in the result — never drop or "
    "summarize away any, and never narrow the list to one category. "
    "Never write counts like \"showing N of M\" - the system adds any count. "
    "Mention only what the request actually specified, not defaulted or "
    "empty fields. Never invent a case, id, or detail not present in the "
    "data you're given."
)


def _specified(parsed: dict) -> dict:
    """The parsed fields the request actually filled in — empty/None ones
    are "not specified" and only invite the model to narrate them."""
    return {k: v for k, v in parsed.items() if v not in (None, "")}


def build_synthesis_message(parsed: dict, result: dict) -> str:
    return (
        f"Parsed request: {json.dumps(_specified(parsed))}\n"
        f"Case tracker result: {json.dumps(result)}\n\n"
        "Write the reply described above."
    )
