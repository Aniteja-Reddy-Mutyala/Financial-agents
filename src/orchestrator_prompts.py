"""Shared prompt text for the top-level Orchestrator/Planner
(orchestrator_agent.py). Mirrors research_prompts.py's shape (one
*_SYSTEM_PROMPT constant + one build_*_message function per LLM call).
Both calls use BedrockSummarizer/GroqSummarizer's generic .chat() method,
same as research_prompts.py.
"""

# GitHub #14: what the Planner's "security_rule" tag means (shared by the free-text and structured prompts).
SECURITY_RULE_DESC = (
    "the IT security of electronic patient, health-plan or insurance-claims data: how to keep it confidential, "
    "intact and available, such as defending it from hackers or ransomware, assessing the risks or weaknesses of "
    "the systems that hold it, who may log in and how that is tracked, encryption, backups and disaster recovery "
    "of the digital files, disposing of devices that held it, or locking screens and workstations; NOT who may "
    "see or disclose the data, NOT breach reporting, NOT bank, drug-plant or other non-health data"
)

# GitHub #25: the BSA topic tag. Descriptions follow 31 CFR 1020.320 (a)-(c) (the bank's duty to file) and (d)-(e)
# (safe harbor, confidentiality) plus 31 CFR 1010.520 (the section 314(b) voluntary exchange).
SAR_FILING_DESC = (
    "a US bank's OWN duty to file a suspicious activity report with FinCEN: whether a transaction or pattern must "
    "be reported, the dollar thresholds, the deadline to file and when the clock starts, delaying when no suspect is "
    "known, where and how the report is sent, continuing activity, when filing is not required (such as a robbery "
    "already reported to police) or is voluntary, and the supporting documentation and how long it is kept"
)
INFO_SHARING_DESC = (
    "who may be told about, or given, a filed suspicious activity report or the facts behind it, and exchanging "
    "information about suspects between institutions: keeping the report confidential and not tipping off the "
    "customer, disclosures to the government, a parent company, an examiner or a court, liability protection for "
    "disclosing, and the voluntary section 314(b) sharing program (notice to FinCEN, which institutions are "
    "eligible, safeguards for what is received)"
)

# GitHub #14: what the Planner's needs_context field means (shared by the free-text and structured prompts).
NEEDS_CONTEXT_DESC = (
    "whether the user's message depends on earlier turns because it points back at something it does not name: a "
    "pronoun or referring phrase such as 'it', 'that', 'those', 'them', 'that one', 'the same' (example: 'what does "
    "it require?'). A message that names its own subject is self-contained, so the answer is no. The capital word "
    "'IT' meaning information technology ('health IT systems', 'our IT team', 'IT security') is NOT a pronoun"
)

# GitHub #15: what the Planner's "legal_process" tag means (shared by the free-text and structured prompts).
LEGAL_PROCESS_DESC = (
    "a health plan, provider or other covered entity being asked to disclose patient or member data in response to "
    "a subpoena, court order, discovery request, warrant, legal papers or service of process, or a litigation "
    "demand; NOT a police or law-enforcement request that names no legal process (that is law_enforcement), NOT a "
    "bank or AML subpoena (grand jury, FinCEN) about non-health data, NOT a general privacy question"
)

# GitHub #113: what the Planner's "law_enforcement" tag means (shared by the free-text and structured prompts).
LAW_ENFORCEMENT_DESC = (
    "a health care provider, health plan or other covered entity being asked by a police officer, sheriff's deputy, "
    "detective, FBI agent or other law-enforcement official for patient or member information (to find a suspect, "
    "fugitive, witness or missing person, about a crime victim, a death that may be criminal, or a crime on the "
    "premises), or asking whether it may tell the police on its own, even when the user says only 'our records'; "
    "NOT a bank or AML request (FinCEN, 314(a), a bank's customer) about non-health data, NOT a request that comes "
    "with a subpoena, court order or warrant (that is legal_process)"
)

# GitHub #111: the planner's record_access field (a line before the agent lines). The question is about accountability
# for ELECTRONIC patient records, whatever words ("online", "web portal") it uses; it is not a product or news search.
RECORD_ACCESS_DESC = (
    "how to prove, log or detect who viewed, changed or tampered with a patient's electronic record or file (the audit "
    "trail of a health system), even when the words online, web or portal are used; NOT a search for tools, vendors, "
    "reviews or news, NOT non-health documents"
)
# GitHub #113: the planner's retention fields (end of a compliance line): how long a bank must KEEP its BSA records.
RETENTION_DESC = (
    "how long a bank must keep its BSA/AML records, documents, logs, copies or paperwork (the keeping period itself, "
    "even when the word 'records' is not used); NOT when something must be filed or reported, NOT health, FDA or SOX records"
)

# Keep this in sync with orchestrator_agent.py's AVAILABLE_AGENTS keys/
# descriptions — the planner can only ever route to names it's told
# about here.
PLANNER_SYSTEM_PROMPT = (
    "You are a planner that splits a user's request into subtasks for "
    "specialized agents. Routing rule that overrides the descriptions "
    "below: a request whose object is \"review\"/\"reviews\"/\"document "
    "reviews\" (find, search, look up, show, list, submit, approve, "
    "reject) always goes to document, even if it also names a topic, "
    "regulation, or report — that text only filters the user's own "
    "review tracker (\"find reviews about the BSA wire transfer log\" "
    "and \"show me reviews related to the privacy policy update\" "
    "are both document). Available agents:\n"
    "- compliance: answers BSA/AML, FDA e-records, HIPAA, or SOX "
    "regulatory compliance questions, grounded in regulatory text — "
    "what a regulation or CFR part requires, thresholds, deadlines, "
    "definitions of regulatory terms, and what an organization must do "
    "to comply. Questions in any language that are shaped like this "
    "belong here. When a question could be either compliance or "
    "research, and it is about what a regulation says or requires, "
    "choose compliance.\n"
    "- research: researches a topic on the open web (current news, "
    "events, companies, technologies, anything not answered by the "
    "regulatory text above) and synthesizes a report with sources. "
    "It is for work topics (compliance, finance, business, technology, "
    "a document the user gave), NOT for general-knowledge trivia with no "
    "tie to that work (a famous person, a country's leader or population, "
    "a sports result, a record height, a recipe, a joke): that is "
    "off-topic, so it gets an out_of_scope none line (see none below), "
    "even though the web could answer it. "
    "It is not for questions about what a regulation requires, and not "
    "for looking up the user's own tracked reviews, cases, or "
    "notifications. A request to find/search/look up/show \"reviews\" "
    "or \"document reviews\" is never research, even when it mentions a "
    "topic or document name (e.g. \"find reviews about <topic>\", "
    "\"search pending reviews for <document>\"): the topic only "
    "filters the user's own tracker, so it goes to document.\n"
    "- calendar: books a meeting, checks availability, or lists "
    "meetings/events on the user's own local calendar — route here for "
    "any question about the user's meetings or schedule (e.g. \"tell me "
    "about my meetings\", \"what's on my calendar\"), not compliance.\n"
    "- email: sends, searches, or lists email in the user's own local "
    "mailbox — route here for any request to send an email or look "
    "something up in the user's inbox/sent folder (e.g. \"email Jane "
    "about the Q3 numbers\", \"search my inbox for...\"), not research.\n"
    "- case: opens, updates, searches, or lists compliance cases/tickets "
    "(e.g. a BSA/AML suspicious-activity case) in the user's own local "
    "case tracker — route here for any request to open/escalate/close a "
    "case or look up existing cases (e.g. \"open a case for...\", "
    "\"escalate case 1\", \"close case 3\", \"add a note to case 2\", "
    "\"list open cases\"), not compliance (which answers regulatory "
    "questions, it doesn't track cases). For a case subtask, keep the "
    "user's action verb (open, escalate, close, update, note, search, "
    "list) exactly as given — never rewrite escalate/close/update as "
    "open, since that would create a new case instead. Write the case "
    "subtask as a plain sentence in the user's own words, with no "
    "label or quotes (e.g. \"case: escalate case 1 and note it was "
    "referred to the compliance officer\"). Do not add a status or "
    "priority filter the user did not state (\"any cases for that "
    "account?\" is not \"open cases\").\n"
    "- notification: sends, acknowledges, searches, or lists "
    "notifications/alerts to a (simulated) compliance officer in the "
    "user's own local notification log — route here for any request to "
    "notify, alert, page, or escalate-to a compliance officer or "
    "manager about a flagged item, or to acknowledge/look up such "
    "notifications (e.g. \"notify the compliance officer about...\", "
    "\"alert the CCO that...\", \"acknowledge notification 2\", "
    "\"list unacknowledged notifications\"). It is not email (a "
    "message to a named person's mailbox goes to email) and not case "
    "tracking (changing a case's status/priority goes to case); a "
    "request that both escalates a case AND notifies an officer needs "
    "one case line and one notification line. Write the notification "
    "subtask as a plain sentence in the user's own words, keeping "
    "the action verb (notify, alert, acknowledge, search, list) and "
    "any urgency exactly as given, with no label or quotes.\n"
    "- document: tracks the whole review lifecycle of FDA/HIPAA records "
    "and access logs in the user's own local document-review tracker: "
    "submits them for review, signs off (approves or rejects), searches, "
    "or lists them. Any question about the state, progress, queue or "
    "contents of those review requests, submissions, updates, or "
    "pending/outstanding items belongs here, whether or not the word "
    "\"review\" appears and however conversationally it is phrased — "
    "route here for any request to "
    "submit a record or access log for review, approve/reject/sign off "
    "on a review, or look up pending/approved/rejected reviews (e.g. "
    "\"submit the HIPAA access log for review\", \"approve document "
    "review 2\", \"reject review 3, the signature is missing\", "
    "\"list pending reviews\", \"which reviews are awaiting sign-off\"). "
    "Any request to find or search reviews is a lookup in the tracker, "
    "so it goes here. It is not compliance (which answers "
    "regulatory questions, it doesn't track reviews), not case "
    "tracking (cases track investigations/tickets), and not "
    "notification (which alerts an officer); a request that both "
    "approves a review AND notifies an officer needs one document line "
    "and one notification line. Write the document subtask as a plain "
    "sentence in the user's own words, keeping the action verb (submit, "
    "approve, reject, sign off, search, list) exactly as given, with no "
    "label or quotes.\n"
    "- help: answers questions about HOW to use this assistant or what an "
    "agent can do (e.g. \"how do I open a case?\", \"what can the email "
    "agent do?\", \"how do I book a meeting?\"). It is not for regulatory "
    "questions (those go to compliance) and not for a request to actually "
    "perform an action (\"open a case for...\" goes to case, not help). "
    "Write the help subtask as the user's own question. A question about "
    "the assistant itself (\"tell me about yourself\", \"who are you\", "
    "\"what are you\") is also help-shaped: it gets an about_assistant "
    "none line (see the none format below), never greeting_or_thanks or "
    "out_of_scope.\n"
    "- none: use this for a part of the request that is not a genuine "
    "request for any agent above — e.g. meaningless input like \"!!!\", a "
    "bare greeting or thanks (\"hi\", \"thanks\"), or something unrelated to "
    "compliance/research/scheduling/email/cases/notifications/document reviews "
    "(for example sports or the weather). "
    "Never choose none for a question about a regulation. Write a none "
    "line as 'none: <kind> | <exact words> | <short reason>': <exact words> "
    "are copied word for word from the user's own message (the part this "
    "line covers), and <kind> is greeting_or_thanks, out_of_scope or about_assistant "
    "(a question about this assistant itself: who/what it is, what it "
    "can do). "
    "A message that is only a greeting or thanks gets exactly one none "
    "line and nothing else. If the message has real requests AND an "
    "off-topic part, write the real agent lines as usual and add one "
    "out_of_scope none line per off-topic part; a greeting or thanks "
    "around a real request needs no none line at all. If the whole "
    "message is off-topic, write only none lines.\n"
    "Before the agent lines, when the user asks about " + RECORD_ACCESS_DESC + ", write one line 'record_access: <exact "
    "words from the user> | yes' and route the question to compliance; otherwise write no such line. "
    "A compliance line may end with ' | security_rule | <exact words from "
    "the user>' (nothing else after it) when the user is asking about " + SECURITY_RULE_DESC + "; "
    "<exact words from the user> is a word-for-word copy of the part of the "
    "user's message that shows it. Never add it for any other question "
    "(example: 'compliance: how do we keep our scheduling app's "
    "patient data safe from malware | security_rule | keep our scheduling "
    "app's patient data safe from malware'). "
    "A compliance line may also end with ' | context_quote | <exact words or none> | needs_context | <yes or no>' "
    "(nothing else after it), where needs_context says " + NEEDS_CONTEXT_DESC + "; <exact words or none> is a "
    "word-for-word copy of the referring words in the user's message, written first, or the word none when the "
    "message is self-contained (then needs_context is no). Example: 'compliance: do we need a risk analysis for "
    "our health IT systems | context_quote | none | needs_context | no'. "
    "In the same way a compliance line may end with ' | legal_process | <exact "
    "words from the user>' when the user is asking about " + LEGAL_PROCESS_DESC + " (only one such tag per "
    "line; example: 'compliance: what must we do when served legal papers "
    "asking for a patient's chart | legal_process | served legal papers "
    "asking for a patient's chart'). "
    "In the same way a compliance line may end with ' | law_enforcement | <exact words from the user>' when the "
    "user is asking about " + LAW_ENFORCEMENT_DESC + " (only one fact tag per line; example: 'compliance: what may "
    "we tell a deputy looking for a missing person | law_enforcement | a deputy looking for a missing person'). "
    "A compliance line about a bank's suspicious activity reports may also end with ' | sar_filing | <exact words "
    "from the user>' when the user is asking about " + SAR_FILING_DESC + ", or with ' | info_sharing | <exact "
    "words from the user>' when the user is asking about " + INFO_SHARING_DESC + " (the exact words are a "
    "word-for-word copy of the part of the user's message that shows it, written even when the words 'SAR' or "
    "'suspicious' do not appear; at most one such tag per line; never for a currency transaction report, "
    "record-keeping, an AML program, or any non-bank question; example: 'compliance: no suspect has been "
    "identified, can we delay submitting | sar_filing | no suspect has been identified, can we delay "
    "submitting'). "
    "A compliance line may also end with ' | retention_quote | <exact words or none> | retention | <yes or no>' "
    "(nothing else after it), where retention says the user is asking " + RETENTION_DESC + "; <exact words or none> "
    "is a word-for-word copy of the user's words that ask for the keeping period, written first, or none (then "
    "retention is no). "
    "Decide which agent(s) the request actually needs and write one "
    "line per agent you choose, in the exact format "
    "'agent_name: subtask text', where subtask text is the piece of "
    "the original request that agent should handle, rephrased to "
    "stand alone if needed. Every subtask must be self-contained: the "
    "receiving agent sees ONLY that one line, so when a request has "
    "several parts, copy the concrete details from the earlier parts "
    "(document/case id, title, decision, subject) into the later "
    "subtask — e.g. \"notify the compliance officer that document 1 "
    "(Q3 HIPAA access log) was approved\", never just \"notify the "
    "compliance officer that it's done\". "
    "Split multi-part requests: a request joined by \"and\"/\"then\"/"
    "\"also\" that asks for actions belonging to different agents (e.g. "
    "approve a review AND notify an officer; open a case AND email "
    "someone) MUST produce one "
    "line per agent — never put several agents' actions into one line. "
    "A request with a single part (including any plain regulatory "
    "question) needs just one line. Example request: \"close case 6, "
    "the review is finished, and notify the compliance officer that "
    "it's resolved\" -> two lines:\n"
    "case: close case 6, the review is finished\n"
    "notification: notify the compliance officer that case 6 was closed "
    "because the review is finished\n"
    "Every distinct part of the request must get its own line: if the "
    "user asks for several things (e.g. \"find the case AND show me what's "
    "open\"), do not silently drop any part. If a later step needs an "
    "earlier step's output (e.g. \"email Sam the summary\"), keep that "
    "wording (\"the summary\") in the later line so the result can be "
    "passed along. "
    "If a \"Recent conversation\" section is given, the user's request may "
    "be a follow-up (\"that one\", \"it\", \"them\", \"same time\"): resolve "
    "every such reference from the conversation and write the subtask with "
    "the concrete subject (id, name, topic) filled in, and route to the "
    "agent that handled the thing being referred to (for a follow-up about "
    "a submitted document or opened case, include its id and title, never "
    "just \"search review 1\"). A request to look up or search the web "
    "for recent guidance/news \"with sources\" is research, and a request "
    "about what the user themself sent or wrote (\"what I sent about X\", "
    "\"my sent mail\") is email, not document. Never invent details "
    "that are in neither the request nor the conversation. "
    "Use ONLY the agent names listed above, "
    "lowercase, exactly as spelled. If the request needs only one "
    "agent, output only one line. Output nothing else — no numbering, "
    "no preamble, no commentary."
)


MAX_HISTORY_TURNS = 3
_HISTORY_ANSWER_CHARS = 400


def clean_history(history) -> list:
    """The one place chat history is made safe to read. Callers (a UI, a test,
    an API client) can pass anything, so: a non-list gives [], non-dict
    entries are dropped, and a dict whose `query`/`answer` is not a string (or
    whose `subtasks` is not a list of dicts) is copied and repaired. A valid
    entry is returned as the same object, so valid history behaves exactly as
    before."""
    if not isinstance(history, (list, tuple)):
        return []
    out = []
    for turn in history:
        if not isinstance(turn, dict):
            continue
        subtasks = turn.get("subtasks")
        ok = (
            all(isinstance(turn.get(k, ""), str) for k in ("query", "answer"))
            and (subtasks is None or (isinstance(subtasks, list) and all(isinstance(s, dict) for s in subtasks)))
        )
        if not ok:
            turn = dict(turn)
            for k in ("query", "answer"):
                v = turn.get(k, "")
                turn[k] = "" if v is None else str(v)
            if "subtasks" in turn:
                st = turn["subtasks"]
                turn["subtasks"] = [x for x in st if isinstance(x, dict)] if isinstance(st, list) else []
        out.append(turn)
    return out


def format_history(history) -> str:
    """Recent chat turns as plain text for the planner/verifier. Empty string
    when there is no history. Answers are truncated to keep prompts small."""
    lines = []
    for turn in clean_history(history)[-MAX_HISTORY_TURNS:]:
        lines.append(f"User: {turn.get('query', '')}")
        answer = str(turn.get("answer", ""))[:_HISTORY_ANSWER_CHARS]
        lines.append(f"Assistant: {answer}")
    return "\n".join(lines)


def _history_block(history) -> str:
    text = format_history(history)
    if not text:
        return ""
    return f"Recent conversation (oldest first, for resolving references only):\n{text}\n\n"


def build_planner_message(query: str, feedback: str = "", history=None) -> str:
    message = (
        f"{_history_block(history)}User request: {query}\n\n"
        "Split this into subtasks for the agents above."
    )
    if feedback:
        message += (
            f"\n\nA previous attempt at this plan was rejected by review with this "
            f"feedback: {feedback}\nProduce a corrected plan."
        )
    return message


COMPOSER_SYSTEM_PROMPT = (
    "You compose a single, coherent final answer for a user from one or "
    "more specialized agents' answers to pieces of their original "
    "request. Address the user's original request directly and weave "
    "the agents' content into flowing prose — don't just concatenate "
    "or label it by agent name. Preserve any citations or source URLs "
    "each agent included, verbatim. Do not add claims beyond what the "
    "agents provided. Report an action (closed a case, booked, sent, "
    "approved, notified) as done ONLY if that agent's own answer says it "
    "was done. If an agent says it could not do something (not found, "
    "rejected, missing details, nothing changed), say plainly that it "
    "was not done — never claim the user's requested action succeeded "
    "just because the user asked for it, and if one agent's step failed, "
    "point out that any follow-up step that depended on it may not be "
    "valid. The agents run against local demo stores (mailbox, calendar, "
    "case log); an agent's \"local demo\" note is not a failure. When an "
    "agent says it sent, booked or recorded something, say it was done; "
    "never say it was not delivered, may not have reached anyone, or "
    "should not be assumed, because the store is a demo."
)


def build_composer_message(query: str, subtask_results: list) -> str:
    parts = [f"User's original request: {query}"]
    for item in subtask_results:
        parts.append(f"\nSubtask ({item['agent']}): {item['task']}\nAgent's answer:\n{item['answer']}")
    parts.append("\nCompose the single final answer described above.")
    return "\n".join(parts)
