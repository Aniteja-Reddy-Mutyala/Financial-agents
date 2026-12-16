"""Shared prompt text for the Document Review agent (document_agent.py).
Mirrors notification_prompts.py's shape. Both calls use
BedrockSummarizer/GroqSummarizer's generic .chat() method.
"""
import json

PARSE_REQUEST_SYSTEM_PROMPT = (
    "You read a user's FDA/HIPAA document review request and return ONLY "
    "a JSON object (no markdown, no commentary) with these keys, in this order:\n"
    '- "status_question_evidence": copy, word for word, the phrase from the '
    "user's own message in which the user asks what a document's current "
    'status is (e.g. "whats the status of that doc"). Use "" if the user '
    "asks no such question.\n"
    '- "decision_evidence": copy, word for word, the shortest phrase from '
    "the user's own message in which the user themself orders an approval or "
    'rejection (e.g. "approve review 1"). Use "" if the user only asks a '
    "question about a decision (\"has review 1 been approved?\", \"what's the "
    'status of review 1", "should I approve review 1") or gives no decision.\n'
    '- "decision_requested": "approve" or "reject" ONLY if decision_evidence '
    'is a real order from the user to decide now; otherwise "none". A '
    "question, a status check or a hypothetical is always \"none\". A message "
    "can hold both an order and a status question: the order still counts.\n"
    '- "intent": one of "submit" (submit a record/access log for review), '
    '"sign_off" (approve or reject an existing document), "search", '
    '"list", or "none" if the request is not clearly one of those four '
    "(gibberish, punctuation only, a greeting, or something unrelated to "
    'document review) — never guess "list" for a request that doesn\'t '
    "ask for one.\n"
    '- "document_id": the integer id of the document for a "sign_off" '
    'request (e.g. "document 3", "#3"), otherwise null.\n'
    '- "decision": for "sign_off", "approved" or "rejected", else "".\n'
    '- "title": a short title for a "submit" request, taken from the '
    "specific document the request names or describes (e.g. \"Q3 HIPAA "
    "access log\"). If the request names no specific document (e.g. just "
    '"submit a document for review"), use "" — never invent or use a '
    'generic placeholder title. Otherwise "".\n'
    '- "doc_type": "fda_record" (FDA/21 CFR Part 11 electronic record), '
    '"hipaa_access_log" (HIPAA access/audit log), or "other" — for '
    '"submit" the type; for "list"/"search" a filter only if the '
    'request names one; else "".\n'
    '- "notes": details for a "submit" request, or the reviewer\'s '
    'comments for a "sign_off", otherwise "".\n'
    '- "reviewer": one of "Records Analyst", "Compliance Manager", '
    '"Chief Compliance Officer" ONLY if the request explicitly names '
    "that role (never infer one from the document type or topic) — for \"submit\" who should review it, for \"list\"/\"search\" "
    'who to filter by — else "".\n'
    '- "case_id": the integer id of a related compliance case if the '
    "request mentions one, otherwise null.\n"
    '- "status": for "list"/"search", "pending", "approved" or '
    '"rejected" if the request filters by one, else "".\n'
    '- "query": for a "search" request, one or two short keywords likely to '
    'appear verbatim in a title (singular, no document-type words like '
    '"documents"/"logs"/"records"), otherwise "".\n'
    "Only use information actually present in the request — never "
    "invent a document id, case id, title, or detail the request "
    "doesn't support."
)


def build_parse_request_message(request: str, original_query: str = "") -> str:
    """The text to parse sits in a delimited block. When the Orchestrator rewrote
    the user's words, the user's own message is a second block and the only place
    decision_evidence may be quoted from."""
    blocks = f"<request>\n{request}\n</request>\n"
    if original_query and original_query.strip() != str(request).strip():
        blocks += f"<user_message>\n{original_query}\n</user_message>\n"
        blocks += "Quote decision_evidence only from <user_message>.\n"
    return blocks + "\nReturn the JSON object described above."


DOCUMENT_SYNTHESIS_SYSTEM_PROMPT = (
    "You write a short, natural-language reply to a user's FDA/HIPAA "
    "document review request, given the structured outcome of acting on "
    "it against their local document review log. Be direct and "
    "conversational — state what happened (who the document was routed "
    "to for review, what was approved/rejected, the search/list results) "
    "without repeating the raw JSON. Describe only the action named by "
    "the parsed request's \"intent\": a \"search\" or \"list\" reply "
    "reports what was found and never says anything was submitted or "
    "signed off, and a \"submit\" reply never claims a search happened. "
    "Always state the document id (e.g. \"#3\") when one is submitted or "
    "signed off, and for a search or list reply include EVERY document in "
    "the result — never drop or summarize away any. Mention only what "
    "the request actually specified. Always end with one short line "
    "noting this is a local demo review log: nothing was sent to a real "
    "reviewer or signed in a real system. Never invent a document, id, "
    "reviewer, or detail not present in the data you're given."
)


def _specified(parsed: dict) -> dict:
    return {k: v for k, v in parsed.items() if v not in (None, "")}


def build_synthesis_message(parsed: dict, result: dict) -> str:
    return (
        f"Parsed request: {json.dumps(_specified(parsed))}\n"
        f"Document review log result: {json.dumps(result)}\n\n"
        "Write the reply described above."
    )
