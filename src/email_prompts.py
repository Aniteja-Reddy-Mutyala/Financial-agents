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
    "Write the keys in this order (evidence first, then the decision it supports).\n"
    '- "earlier_email": the exact words in the request that point at an '
    'email already mentioned ("that last one", "the second one", "that '
    'email"), otherwise "".\n'
    '- "draft_evidence": the exact words copied from the request that show '
    "the user does NOT want the email sent now: they want only a draft, "
    "something to look at/review/approve first, or say they will send it "
    'themselves or later (e.g. "for me to look at", "don\'t send yet"). '
    'Otherwise "". A request to send, or a reminder to send ("don\'t forget '
    'to send", "and send it right away"), is NOT draft evidence.\n'
    '- "intent": one of "send", "draft", "search", "list", or "none" if '
    "the request is not clearly one of those (gibberish, punctuation only, "
    "a greeting, or something unrelated) — never guess an intent for a "
    "request that doesn't ask for one. \"draft\" means the user wants an "
    "email written but not sent (it must have draft_evidence); \"send\" "
    "means it should go out now.\n"
    '- "address_evidence": for a "send"/"draft" request, the exact words '
    "copied from the request (or the earlier conversation) that contain "
    'the recipient\'s email address; "" if no email address is written '
    "anywhere. Never make an address up from a name.\n"
    '- "recipient_address": the recipient\'s email address exactly as '
    'written in address_evidence, otherwise "" (several: comma-separated).\n'
    '- "recipient_name": the recipient\'s name as the user wrote it '
    '("Jane", "Dr. Okafor"), otherwise "" (several: comma-separated). If '
    "an \"Earlier conversation\" is given and the request replies to an "
    "email in it, the sender's name/address from there.\n"
    '- "to": recipient_address if there is one, else recipient_name, '
    'else "".\n'
    '- "subject": a short subject line for a "send" request (invent a '
    'reasonable one if none was given), otherwise "".\n'
    '- "supplied_content": for a "send" request, the words copied exactly '
    "from the request that say what the email should say or ask (e.g. "
    "'that the call moved to 3pm'); \"none\" if the request only names a "
    "topic (e.g. 'about the audit results') and gives nothing to say.\n"
    '- "content_evidence": if the message lists earlier results ("[compliance result]"), '
    'the user\'s own words (not the results\') saying what content to send ("just the '
    'threshold", "the case number"), else "".\n'
    '- "content_sources": labels ("compliance", "case") of ONLY the results holding that '
    'content; [] if none.\n'
    '- "content_scope": "part" if the user wants one fact from them ("just the '
    'threshold"), else "whole".\n'
    '- "length_evidence": the user\'s own words limiting length ("2 lines max", "one '
    'sentence"), else "".\n'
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
    "raw JSON. A \"sent_email\" in the mailbox result means the email WAS "
    "sent: say it was sent, never that it was not delivered, did not reach "
    "anyone or failed. End with one short neutral line that the mailbox is "
    "a local demo one, not a connected real email account (do not say "
    "nothing was delivered). Never invent an email, sender, or detail not "
    "present in the data you're given. If the user's request asks about "
    'one particular email (e.g. "the last one", "what did it say"), '
    "answer about that email directly, quoting what its body says. The "
    "emails are listed newest first, so \"the last one\" or \"the latest\" "
    "means the FIRST email in the list, the most recent one. If the "
    "request has more than one part (e.g. an action plus a question like "
    '"who did I send it to?"), answer every part from the data you have, '
    "or say plainly that you can't. If you state how many emails there are, use the "
    "mailbox result's \"total\" if present, else the number of emails listed - never count yourself. When the mailbox result has a \"total\", "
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
