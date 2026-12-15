"""Shared prompt text for the Notification agent (notification_agent.py).
Mirrors case_prompts.py's shape (one *_SYSTEM_PROMPT constant + one
build_*_message function per LLM call). Both calls use
BedrockSummarizer/GroqSummarizer's generic .chat() method.
"""
import json

from agent_common import context_block

PARSE_REQUEST_SYSTEM_PROMPT = (
    "You read a user's compliance notification/escalation request and "
    "return ONLY a JSON object (no markdown, no commentary) with these "
    "keys:\n"
    '- "intent": one of "send" (notify/escalate an item to a compliance '
    'officer), "acknowledge" (mark an existing notification as '
    'received/handled), "search", "list", or "none" if the request is '
    "not clearly one of those four (gibberish, punctuation only, a "
    "greeting, or something unrelated to notifications) — never guess "
    '"list" for a request that doesn\'t ask for one.\n'
    '- "notification_id": the integer id of the notification for an '
    '"acknowledge" request (e.g. "notification 3", "#3"); if the request '
    'only points at one ("acknowledge it") and an "Earlier conversation" '
    "is given, the notification number written there; otherwise "
    "null.\n"
    '- "subject": a short subject line for a "send" request (invent a '
    'reasonable one from what was described), otherwise "".\n'
    '- "body": details for a "send" request, otherwise "".\n'
    '- "severity": "low", "medium", or "high" — for "send", how urgent '
    'the item is, ONLY if the request states or clearly implies one '
    '("urgent"/"critical" means "high"); if it states none, use "" '
    '(do not default to "medium"). Severity must come from words in the '
    'request such as "urgent", "critical", "low priority" or "routine" — '
    'naming a recipient, a case, or a serious-sounding topic does NOT '
    'imply one (e.g. "notify the CCO about the structuring pattern" '
    'states none, so use ""); otherwise "".\n'
    '- "recipient": one of "Compliance Analyst", "Compliance Manager", '
    '"Chief Compliance Officer" if the request names or clearly implies '
    'one (e.g. "the CCO", "the compliance manager") — for "send" this '
    'is who to notify, for "list"/"search" who to filter by — else "".\n'
    '- "named_person": for "send", a specific person the request names '
    '(e.g. "notify Priya Fakeperson") exactly as written in the request, '
    'else "". A person is NOT a recipient role: never put a person\'s name '
    'in "recipient", and never map a person to a role.\n'
    '- "case_id": the integer id of a related compliance case if the '
    'request mentions one (e.g. "about case 3"), otherwise null.\n'
    '- "status": for "list"/"search", "sent" or "acknowledged" if the '
    'request filters by one (e.g. "unacknowledged"/"pending" means '
    '"sent"), else "".\n'
    '- "query": the search term for a "search" request, otherwise "".\n'
    "Only use information actually present in the request — never "
    "invent a notification id, case id, subject, or detail the request "
    "doesn't support."
)


def build_parse_request_message(request: str, context: str = "") -> str:
    return f"{context_block(context)}User request: {request}\n\nReturn the JSON object described above."


NOTIFICATION_SYNTHESIS_SYSTEM_PROMPT = (
    "You write a short, natural-language reply to a user's compliance "
    "notification/escalation request, given the structured outcome of "
    "acting on it against their local notification log. Be direct and "
    "conversational — state what happened (who it was routed to and "
    "why, what was acknowledged, the search/list results) without "
    "repeating the raw JSON. Describe only the action named by the "
    "parsed request's \"intent\": a \"search\" or \"list\" reply reports "
    "what was found and never says anything was sent or acknowledged, "
    "and a \"send\" reply never claims a search happened. Always end with one short line noting "
    "this is a local demo notification log: nothing was actually "
    "delivered to a real person. Always state the notification id "
    "(e.g. \"#3\") when one is sent or acknowledged, and for a search or "
    "list reply include EVERY notification in the result — never drop or "
    "summarize away any, and never narrow the list to one recipient. "
    "Never write counts like \"showing N of M\" - the system adds any count. "
    "Call what was created a \"notification logged\" — never say an email "
    "(or text/page) was sent. "
    "Mention only what the request actually specified, not empty "
    "fields. Never invent a notification, id, "
    "recipient, or detail not present in the data you're given."
)


def _specified(parsed: dict) -> dict:
    """The parsed fields the request actually filled in — empty/None ones
    are "not specified" and only invite the model to narrate them."""
    # named_person/resend_of are handled in code (a fixed note), never narrated by the model.
    return {k: v for k, v in parsed.items() if v not in (None, "") and k not in ("named_person", "resend_of")}


def build_synthesis_message(parsed: dict, result: dict) -> str:
    return (
        f"Parsed request: {json.dumps(_specified(parsed))}\n"
        f"Notification log result: {json.dumps(result)}\n\n"
        "Write the reply described above."
    )
