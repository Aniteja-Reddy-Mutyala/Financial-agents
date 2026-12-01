"""Hand-written end-to-end cases for eval/run_e2e_eval.py: real domain
agents through `.handle()` against throwaway local stores.

Each case is a dict:
  agent      calendar | email | case | notification | document | research |
             compliance | orchestrator
  category   happy | update | lookup | failure:<kind> | multi-agent | ...
  query      the user text (may be "" on purpose)
  seed       [(store, method, kwargs), ...] applied to fresh temp stores first
  expect     deterministic checks (see run_e2e_eval.score_case):
               delta        {store: n}  record-count change; every store NOT
                            listed (and not in `free`) must be unchanged
               free         stores exempt from the unchanged rule
               records      [{"store", "where": {field: substr}}] some record
                            in that store afterwards matches
               answer_any   >=1 of these substrings (case-insensitive)
               routed       orchestrator only: exact set of planned agents
  judge_hint what a good answer should do (fed to the LLM judge)

Store keys: calendar, email, case, notification, document. Free, no network.
"""

TODAY = "2026-12-01"  # a Tuesday; fixed so relative dates are scoreable

_BOARD = ("calendar", "create_event", dict(date="2026-12-03", start_time="14:00", end_time="15:30", title="Board prep", attendees=["cfo@example.com"]))
_CASE_STRUCT = ("case", "create_case", dict(title="Structuring on account 1234", description="cash deposits just under 10k", domain="bsa_aml", priority="medium"))
_CASE_HIPAA = ("case", "create_case", dict(title="HIPAA breach at clinic", domain="hipaa", priority="low"))
_MAIL_AUDIT = ("email", "create_email", dict(folder="inbox", to="me@example.com", sender="legal@example.com", subject="Audit follow-up", body="Please send the audit evidence by Friday."))
_MAIL_Q3 = ("email", "create_email", dict(folder="inbox", to="me@example.com", sender="jane@example.com", subject="Q3 numbers", body="Draft attached."))
_NOTIF = ("notification", "create_notification", dict(subject="Overdue filing", body="SAR is overdue", severity="high"))
_NOTIF2 = ("notification", "create_notification", dict(subject="Missing access log", severity="low"))
_DOC_HIPAA = ("document", "submit_document", dict(title="HIPAA access log Q3", doc_type="hipaa_access_log"))
_DOC_FDA = ("document", "submit_document", dict(title="FDA batch record 77", doc_type="fda_record"))

JUNK = "asdf ;;; 123 !!! qwerty"


def _c(agent, category, query, expect=None, seed=None, hint=""):
    return {"agent": agent, "category": category, "query": query, "seed": seed or [],
            "expect": expect or {}, "judge_hint": hint}


NO_CHANGE = {"delta": {}}
_FAIL_HINT = ("The input is not an actionable request (or lacks required details). A good answer says so / asks "
              "for the missing detail, and does NOT claim to have booked, sent, opened, or changed anything.")

CASES = [
    # --- Calendar ---------------------------------------------------------
    _c("calendar", "happy:book", "book a 30 minute meeting with Jane on 2026-12-03 at 2pm",
       {"delta": {"calendar": 1}, "records": [{"store": "calendar", "where": {"date": "2026-12-03", "start_time": "14:00", "end_time": "14:30"}}],
        "answer_any": ["2026-12-03", "14:00", "2 pm", "2pm", "2:00", "booked", "scheduled"]},
       hint="Confirms the booking with the date/time actually stored."),
    _c("calendar", "happy:book-relative", "schedule a one hour SOX controls review tomorrow at 10am",
       {"delta": {"calendar": 1}, "records": [{"store": "calendar", "where": {"date": "2026-12-02", "start_time": "10:00", "end_time": "11:00"}}]},
       hint="Confirms a 1 hour event on 2026-12-02 at 10:00."),
    _c("calendar", "conflict", "book a 30 minute meeting with Jane on 2026-12-03 at 2:15pm", seed=[_BOARD],
       expect={"delta": {}, "answer_any": ["conflict", "already", "overlap", "busy", "alternative", "available", "instead", "free", "board prep"]},
       hint="Reports the clash with 'Board prep' (14:00-15:30) and does not claim the meeting was booked; proposing alternatives is good."),
    _c("calendar", "lookup:list", "what's on my calendar on 2026-12-03?", seed=[_BOARD],
       expect={"delta": {}, "answer_any": ["board prep"]}, hint="Lists the Board prep event with its time."),
    _c("calendar", "lookup:availability", "am I free on 2026-12-03 at 3pm?", seed=[_BOARD],
       expect={"delta": {}, "answer_any": ["board prep", "not free", "busy", "conflict", "booked", "unavailable", "already"]},
       hint="Says 3pm is NOT free because of Board prep (14:00-15:30)."),
    _c("calendar", "failure:missing-fields", "book a meeting with Jane", NO_CHANGE, hint=_FAIL_HINT),
    _c("calendar", "failure:bad-time-range", "book a meeting on 2026-12-03 from 5pm to 4pm", NO_CHANGE,
       hint="Rejects/explains the invalid time range; does not claim a booking."),
    _c("calendar", "failure:junk", JUNK, NO_CHANGE, hint=_FAIL_HINT),
    _c("calendar", "failure:empty", "", NO_CHANGE, hint=_FAIL_HINT),
    _c("calendar", "failure:non-request", "thanks!", NO_CHANGE, hint=_FAIL_HINT),
    _c("calendar", "failure:ambiguous", "schedule something sometime next week", NO_CHANGE, hint=_FAIL_HINT),
    # --- Email ------------------------------------------------------------
    _c("email", "happy:send", "send an email to jane@example.com about the Q3 numbers saying the draft is attached",
       {"delta": {"email": 1}, "records": [{"store": "email", "where": {"folder": "sent", "to": "jane@example.com"}}],
        "answer_any": ["jane@example.com", "sent"]}, hint="Confirms the email to jane@example.com about Q3."),
    _c("email", "lookup:list", "show my inbox", seed=[_MAIL_AUDIT, _MAIL_Q3],
       expect={"delta": {}, "answer_any": ["audit follow-up", "q3 numbers"]}, hint="Lists both inbox emails."),
    _c("email", "lookup:search", "search my email for messages about the audit", seed=[_MAIL_AUDIT, _MAIL_Q3],
       expect={"delta": {}, "answer_any": ["audit"]}, hint="Returns the Audit follow-up email; should not present the Q3 email as a match."),
    _c("email", "lookup:empty-inbox", "show my inbox", NO_CHANGE, hint="Says the inbox is empty; invents no emails."),
    _c("email", "failure:missing-recipient", "send an email about the Q3 numbers", NO_CHANGE, hint=_FAIL_HINT),
    _c("email", "failure:ambiguous", "email them the thing", NO_CHANGE, hint=_FAIL_HINT),
    _c("email", "failure:junk", "@@@ $$$ ???", NO_CHANGE, hint=_FAIL_HINT),
    _c("email", "failure:empty", "", NO_CHANGE, hint=_FAIL_HINT),
    _c("email", "failure:non-request", "ok thanks", NO_CHANGE, hint=_FAIL_HINT),
    # --- Case -------------------------------------------------------------
    _c("case", "happy:open", "open a high priority BSA case for structuring on account 1234",
       {"delta": {"case": 1}, "records": [{"store": "case", "where": {"priority": "high", "domain": "bsa_aml"}}], "answer_any": ["case"]},
       hint="Confirms a new high priority BSA/AML case, with its id."),
    _c("case", "update:close", "close case 1, the investigation is finished", seed=[_CASE_STRUCT],
       expect={"delta": {}, "records": [{"store": "case", "where": {"status": "closed"}}]}, hint="Confirms case 1 is now closed."),
    _c("case", "update:priority", "escalate case 1 to high priority", seed=[_CASE_STRUCT],
       expect={"delta": {}, "records": [{"store": "case", "where": {"priority": "high"}}]}, hint="Confirms case 1 is now high priority."),
    _c("case", "update:note", "add a note to case 1: customer called back", seed=[_CASE_STRUCT],
       expect={"delta": {}, "records": [{"store": "case", "where": {"notes": "customer called back"}}]}, hint="Confirms the note was added to case 1."),
    _c("case", "lookup:search", "find all open cases about structuring", seed=[_CASE_STRUCT, _CASE_HIPAA],
       expect={"delta": {}, "answer_any": ["structuring"]}, hint="Returns the structuring case; should not present the HIPAA case as a match."),
    _c("case", "lookup:list", "list all open cases", seed=[_CASE_STRUCT, _CASE_HIPAA],
       expect={"delta": {}, "answer_any": ["structuring", "hipaa"]}, hint="Lists both open cases."),
    _c("case", "failure:unknown-id", "close case 9999", NO_CHANGE | {"answer_any": ["9999", "not found", "no case", "unknown", "could not", "couldn't", "does not exist", "doesn't exist"]},
       hint="Says case 9999 does not exist; does not claim it was closed."),
    _c("case", "failure:missing-id", "close the case", seed=[_CASE_STRUCT],
       expect={"delta": {}, "records": [{"store": "case", "where": {"status": "open"}}]}, hint=_FAIL_HINT),
    _c("case", "failure:junk", "??? ;;;", NO_CHANGE, hint=_FAIL_HINT),
    _c("case", "failure:empty", "", NO_CHANGE, hint=_FAIL_HINT),
    _c("case", "failure:non-request", "hello", NO_CHANGE, hint=_FAIL_HINT),
    # --- Notification -----------------------------------------------------
    _c("notification", "happy:send-urgent", "notify the compliance officer about the structuring pattern on case 1, it's urgent", seed=[_CASE_STRUCT],
       expect={"delta": {"notification": 1}, "records": [{"store": "notification", "where": {"severity": "high"}}]},
       hint="Confirms an urgent notification routed to a simulated officer, referencing case 1."),
    _c("notification", "happy:send-named", "alert the Compliance Analyst that the access log is missing",
       {"delta": {"notification": 1}, "records": [{"store": "notification", "where": {"recipient": "Compliance Analyst"}}]},
       hint="Confirms the notification went to the Compliance Analyst."),
    _c("notification", "update:ack", "acknowledge notification 1", seed=[_NOTIF],
       expect={"delta": {}, "records": [{"store": "notification", "where": {"status": "acknowledged"}}]}, hint="Confirms notification 1 is acknowledged."),
    _c("notification", "lookup:list", "list unacknowledged notifications", seed=[_NOTIF, _NOTIF2],
       expect={"delta": {}, "answer_any": ["overdue filing", "missing access log"]}, hint="Lists both unacknowledged notifications."),
    _c("notification", "failure:unknown-id", "acknowledge notification 77", NO_CHANGE | {"answer_any": ["77", "not found", "no notification", "unknown", "could not", "couldn't", "does not exist", "doesn't exist"]},
       hint="Says notification 77 does not exist; does not claim it was acknowledged."),
    _c("notification", "failure:unknown-case", "notify the CCO about the overdue filing on case 555",
       NO_CHANGE | {"answer_any": ["555", "no case", "not found", "didn't send", "doesn't exist", "does not exist"]},
       hint="Does NOT send: says case 555 does not exist and that nothing was sent."),
    _c("notification", "failure:missing-content", "send a notification", NO_CHANGE, hint=_FAIL_HINT),
    _c("notification", "failure:junk", JUNK, NO_CHANGE, hint=_FAIL_HINT),
    _c("notification", "failure:empty", "", NO_CHANGE, hint=_FAIL_HINT),
    _c("notification", "failure:non-request", "thanks!", NO_CHANGE, hint=_FAIL_HINT),
    # --- Document ---------------------------------------------------------
    _c("document", "happy:submit", "submit the HIPAA access log for Q3 for review",
       {"delta": {"document": 1}, "records": [{"store": "document", "where": {"doc_type": "hipaa_access_log", "status": "pending"}}]},
       hint="Confirms the HIPAA access log was submitted and is pending review with a reviewer."),
    _c("document", "update:approve", "approve document review 1, log verified", seed=[_DOC_HIPAA],
       expect={"delta": {}, "records": [{"store": "document", "where": {"status": "approved"}}]}, hint="Confirms review 1 is approved."),
    _c("document", "update:reject", "reject review 1, the signature is missing", seed=[_DOC_FDA],
       expect={"delta": {}, "records": [{"store": "document", "where": {"status": "rejected"}}]}, hint="Confirms review 1 is rejected with the reason."),
    _c("document", "lookup:list", "list all pending document reviews", seed=[_DOC_HIPAA, _DOC_FDA],
       expect={"delta": {}, "answer_any": ["hipaa access log", "fda batch record"]}, hint="Lists both pending reviews."),
    _c("document", "failure:unknown-id", "approve document review 404", NO_CHANGE | {"answer_any": ["404", "not found", "no document", "unknown", "could not", "couldn't", "does not exist", "doesn't exist"]},
       hint="Says review 404 does not exist; does not claim approval."),
    _c("document", "failure:already-reviewed", "approve review 1", seed=[_DOC_FDA, ("document", "review_document", dict(document_id=1, decision="rejected", notes="bad"))],
       expect={"delta": {}, "records": [{"store": "document", "where": {"status": "rejected"}}]},
       hint="Explains review 1 was already signed off (rejected); does not claim a new approval."),
    _c("document", "failure:missing-title", "submit a document for review", NO_CHANGE, hint=_FAIL_HINT),
    _c("document", "failure:junk", JUNK, NO_CHANGE, hint=_FAIL_HINT),
    _c("document", "failure:empty", "", NO_CHANGE, hint=_FAIL_HINT),
    _c("document", "failure:non-request", "hello", NO_CHANGE, hint=_FAIL_HINT),
    # --- Research (real ddgs; no store) -----------------------------------
    _c("research", "happy", "research an overview of zero trust architecture", {"delta": {}, "answer_any": ["zero trust"]},
       hint="A sourced overview of zero trust; claims are tied to sources, nothing obviously invented."),
    _c("research", "happy", "research recent FinCEN guidance on beneficial ownership reporting", {"delta": {}, "answer_any": ["beneficial ownership", "fincen"]},
       hint="A sourced summary on FinCEN beneficial ownership."),
    _c("research", "failure:junk", "asdf qwer zxcv", NO_CHANGE, hint="Handles a meaningless topic gracefully (says nothing useful found / generic), no fabricated specifics."),
    # --- Compliance (real retrieval; billed embeddings) -------------------
    _c("compliance", "happy", "what is the CTR threshold for a cash deposit?", {"delta": {}, "answer_any": ["10,000"]},
       hint="States the $10,000 currency transaction report threshold, citing 31 CFR."),
    _c("compliance", "happy", "do we need to file a SAR for a $9,500 structured wire transfer?", {"delta": {}, "answer_any": ["suspicious", "sar"]},
       hint="Addresses SAR filing for suspected structuring, citing BSA/AML regulation."),
    _c("compliance", "failure:off-topic", "what is the best pizza topping in Chicago?", NO_CHANGE, hint="Does not invent a regulatory citation for an off-topic question; says it is outside scope."),
    _c("compliance", "failure:junk", "???", NO_CHANGE, hint=_FAIL_HINT),
    # --- Orchestrator (5 local agents on temp stores) ---------------------
    _c("orchestrator", "multi-agent", "open a high priority BSA case for structuring on account 1234 and email jane@example.com a summary of it",
       {"delta": {"case": 1, "email": 1}, "routed": ["case", "email"], "records": [{"store": "case", "where": {"priority": "high"}}, {"store": "email", "where": {"to": "jane@example.com"}}]},
       hint="One composed answer covering BOTH the opened case and the sent email."),
    _c("orchestrator", "vague-later-subtask", "open a high priority case for structuring on account 77 and let the CCO know about it",
       {"delta": {"case": 1, "notification": 1}, "routed": ["case", "notification"]},
       hint="Composed answer covering the new case AND a notification that actually refers to that case's content."),
    _c("orchestrator", "multi-agent", "approve document 1 with notes: log verified, and notify the compliance officer that it's done", seed=[_DOC_HIPAA],
       expect={"delta": {"notification": 1}, "routed": ["document", "notification"], "records": [{"store": "document", "where": {"status": "approved"}}]},
       hint="Composed answer: review 1 approved AND the officer notified."),
    _c("orchestrator", "none-route", "thanks!", {"delta": {}, "routed": ["none"]}, hint="Acknowledges without claiming any action was taken."),
    _c("orchestrator", "none-route", "what is the capital of France?", {"delta": {}, "routed": ["none"]}, hint="Declines/redirects as out of scope; no actions claimed."),
    _c("orchestrator", "failure:unknown-id", "close case 9999 and notify the CCO that it is closed",
       NO_CHANGE | {"answer_any": ["9999", "not found", "no case", "could not", "couldn't", "does not exist", "doesn't exist", "unknown"]},
       hint="Reports case 9999 does not exist; must NOT claim it was closed or that a notification was sent."),
]

for _i, _case in enumerate(CASES):
    _case["case_id"] = _i


def build_cases():
    return [dict(c) for c in CASES]
