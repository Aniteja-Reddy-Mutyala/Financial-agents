"""Shared prompt text for the Email agent (email_agent.py). Mirrors
calendar_prompts.py's/research_prompts.py's shape (one *_SYSTEM_PROMPT
constant + one build_*_message function per LLM call). Both calls use
BedrockSummarizer/GroqSummarizer's generic .chat() method, same as the
other agents.
"""
import json

from agent_common import context_block

PARSE_REQUEST_SYSTEM_PROMPT = (
    "You read a user's email-related request and return ONLY a JSON "
    "object (no markdown, no commentary) with these keys:\n"
    '- "earlier_email": the exact words in the request that point at an '
    'email already mentioned ("that last one", "the second one", "that '
    'email"), otherwise "".\n'
    '- "intent": one of "send", "search", "list", or "none" if the '
    "request is not clearly one of those (gibberish, punctuation only, "
    "a greeting, or something unrelated) — never guess an intent for a "
    "request that doesn't ask for one.\n"
    '- "to": the recipient\'s name/email for a "send" request, '
    'otherwise "". If an "Earlier conversation" is given and the request '
    'replies to or follows up on an email in it ("reply to that one"), '
    "the recipient's address exactly as it is written there.\n"
    '- "subject": a short subject line for a "send" request (invent a '
    'reasonable one if none was given), otherwise "".\n'
    '- "supplied_content": for a "send" request, the words copied exactly '
    "from the request that say what the email should say or ask (e.g. "
    "'that the call moved to 3pm'); \"none\" if the request only names a "
    "topic (e.g. 'about the audit results') and gives nothing to say.\n"
    '- "body": the email body for a "send" request, written in the '
    "user's voice and addressed TO the recipient (greeting, second "
    "person 'you', sign-off) - never the user's instruction repeated "
    "verbatim like 'tell her ...'. Include the content the user gave, "
    "add nothing they didn't say, and never leave placeholders like "
    "'[Your Name]' (omit the signature name instead), otherwise \"\".\n"
    '- "query": the 1-3 key content words to search for in a "search" '
    "request (e.g. 'SAR backlog'), not the whole sentence and never a "
    'pointer like "that last one", otherwise "".\n'
    '- "party": for a "search" about a specific person or address, that '
    "address or name copied exactly as the user wrote it (e.g. "
    "'sam.test@example.com'); if the request points at an earlier email "
    'and an "Earlier conversation" is given, the person it names there; '
    "otherwise \"\".\n"
    '- "direction": with a party, "from" if the user wants mail from them, '
    '"to" if mail to them, "either" if both or unclear, otherwise "".\n'
    '- "folder": "inbox" or "sent" — which folder the request concerns '
    '("search"/"list" only; "sent" if the user refers to what THEY sent/wrote, '
    'default "inbox" if not specified).\n'
    "Only use information actually present in the request — never "
    "invent a recipient, subject, or body detail the request doesn't "
    "support."
)


def build_parse_request_message(request: str, context: str = "") -> str:
    return f"{context_block(context)}User request: {request}\n\nReturn the JSON object described above."


EMAIL_SYNTHESIS_SYSTEM_PROMPT = (
    "You write a short, natural-language reply to a user's email "
    "request, given the structured outcome of acting on it against "
    "their local mailbox. Be direct and conversational — state what "
    "happened (sent, the search/list results) without repeating the "
    "raw JSON. Always end with one short line noting this is a local "
    "demo mailbox, not a connected real email account — nothing is "
    "actually delivered. Never invent an email, sender, or detail not "
    "present in the data you're given. If the user's request asks about "
    'one particular email (e.g. "the last one", "what did it say"), '
    "answer about that email directly, quoting what its body says. The "
    "emails are listed newest first, so \"the last one\" or \"the latest\" "
    "means the FIRST email in the list, the most recent one. If the "
    "request has more than one part (e.g. an action plus a question like "
    '"who did I send it to?"), answer every part from the data you have, '
    "or say plainly that you can't. When the mailbox result has a \"total\", "
    "it is the full count in that folder (only some may be listed). Name "
    "recipients by their email address."
)


def build_synthesis_message(parsed: dict, result: dict, request: str = "") -> str:
    asked = f"User request: {request}\n" if request else ""
    return (
        f"{asked}Parsed request: {json.dumps(parsed)}\n"
        f"Mailbox result: {json.dumps(result)}\n\n"
        "Write the reply described above."
    )
