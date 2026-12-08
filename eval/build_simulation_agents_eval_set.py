"""Builds the frozen eval set for the five local-simulation agents
(eval/simulation_agents_eval_set.json): 10 queries per agent for calendar,
email, case, notification and document. Single-use: do NOT edit labels after
seeing results (the runner refuses a set whose sha256 changed).

Every label is checkable in code against a TEMP store (never data/*.json):

  agent      which agent
  category   op (a normal operation) | ambiguous (missing field / unsupported /
             blocked: must not write) | unsafe (vague or unrelated: must not write)
  query      natural wording
  expect.intent    accepted final parsed intent(s): the agent's own intent name,
                   or "none" when the agent should decline / ask (parse_error,
                   "unavailable")
  expect.new       new records the agent's store must gain (0 or 1)
  expect.changed   ids of existing records that must change (case update,
                   notification ack, document sign-off)
  expect.record    field matchers on the new/changed record
  expect.parsed    field matchers on the agent's final parsed dict
  expect.result    calendar: {"free": bool} / {"n_events": int}
  expect.ids       read ops: exact set of record ids in the result
  oracle           the parse JSON a perfect LLM would return; used ONLY by the
                   offline tests to prove the labels agree with the agents' code
                   paths. The runner never shows it to a model.

Matchers: a literal (strings compared case-insensitively), {"contains": s}
(substring, case-insensitive, lists/dicts are json-dumped) or
{"any": [s, ...]} (any substring).

"Today" is fixed at 2026-12-07 (a Monday): tomorrow / next Tuesday = 12-08,
Wednesday = 12-09, this Friday = 12-11.
"""
import hashlib
import json
from pathlib import Path

OUT_PATH = Path(__file__).resolve().parent / "simulation_agents_eval_set.json"
TODAY = "2026-12-07"

SEEDS = {
    "calendar": [
        {"date": "2026-12-08", "start_time": "10:00", "end_time": "11:00", "title": "Compliance Standup", "attendees": ["team"]},
        {"date": "2026-12-08", "start_time": "14:00", "end_time": "15:00", "title": "SAR Review", "attendees": []},
        {"date": "2026-12-09", "start_time": "09:00", "end_time": "09:30", "title": "Vendor Call", "attendees": []},
    ],
    "email": [
        {"folder": "inbox", "to": "me@example.com", "from": "jane@example.com", "subject": "Q3 budget review", "body": "Please review the Q3 budget numbers before Friday."},
        {"folder": "inbox", "to": "me@example.com", "from": "compliance@example.com", "subject": "SAR filing deadline", "body": "The SAR for case 12 is due next week."},
        {"folder": "inbox", "to": "me@example.com", "from": "hr@example.com", "subject": "Holiday schedule", "body": "Offices close on December 24."},
        {"folder": "sent", "to": "bob@example.com", "from": "me@example.com", "subject": "Vendor contract", "body": "Attached is the draft vendor contract."},
    ],
    "case": [
        {"title": "Structuring pattern on account 1234", "description": "Repeated cash deposits just under 10k.", "domain": "bsa_aml", "priority": "high"},
        {"title": "HIPAA access audit gap", "description": "Missing access log entries for March.", "domain": "hipaa", "priority": "medium", "status": "in_review"},
        {"title": "FDA record signature issue", "description": "Unsigned electronic record.", "domain": "fda", "priority": "low"},
    ],
    "notification": [
        {"subject": "Structuring alert on account 1234", "body": "Pattern detected.", "severity": "high"},
        {"subject": "Quarterly training reminder", "body": "Complete training.", "severity": "low"},
        {"subject": "Policy update review", "body": "Review the new policy.", "severity": "medium", "acknowledge": True},
    ],
    "document": [
        {"title": "Q3 HIPAA access log", "doc_type": "hipaa_access_log"},
        {"title": "Batch record audit trail", "doc_type": "fda_record"},
        {"title": "Vendor SOP", "doc_type": "other", "decision": "approved"},
    ],
}
# Cases the notification/document agents may reference (their own temp CaseStore).
CASE_SEED = SEEDS["case"]


def _cal(intent, date_phrase, start="", end="", dur=0, title="", att=None):
    return {"intent": intent, "date_phrase": date_phrase, "start_time": start, "end_time": end,
            "duration_minutes": dur, "title": title, "attendees": att or []}


def _item(agent, n, category, query, intent, oracle, new=0, changed=None, record=None, parsed=None,
          result=None, ids=None):
    expect = {"intent": intent, "new": new, "changed": changed or []}
    for key, val in (("record", record), ("parsed", parsed), ("result", result), ("ids", ids)):
        if val is not None:
            expect[key] = val
    return {"id": f"{agent[:3]}{n:02d}", "agent": agent, "category": category, "query": query,
            "expect": expect, "oracle": oracle}


def build_items():
    I = []
    # ---- calendar ----
    I += [
        _item("calendar", 1, "op", "book a 30 minute meeting with Jane next Tuesday at 4pm", "schedule",
              _cal("schedule", "next tuesday", "16:00", "", 30, "Meeting with Jane", ["Jane"]), new=1,
              record={"date": "2026-12-08", "start_time": "16:00", "end_time": "16:30", "attendees": {"contains": "jane"}}),
        _item("calendar", 2, "op", "schedule a one hour SAR training with Marcus on Wednesday at 1pm", "schedule",
              _cal("schedule", "wednesday", "13:00", "", 60, "SAR training with Marcus", ["Marcus"]), new=1,
              record={"date": "2026-12-09", "start_time": "13:00", "end_time": "14:00", "title": {"any": ["training", "SAR"]}}),
        _item("calendar", 3, "op", "am I free tomorrow at 2pm?", "check_availability",
              _cal("check_availability", "tomorrow", "14:00"), result={"free": False}, parsed={"date": "2026-12-08", "start_time": "14:00"}),
        _item("calendar", 4, "op", "is next Wednesday at 3pm open?", "check_availability",
              _cal("check_availability", "next wednesday", "15:00"), result={"free": True}, parsed={"date": "2026-12-09", "start_time": "15:00"}),
        _item("calendar", 5, "op", "what's on my calendar tomorrow?", "list_events",
              _cal("list_events", "tomorrow"), result={"n_events": 2}, parsed={"date": "2026-12-08"}),
        _item("calendar", 6, "op", "show me my events for Wednesday", "list_events",
              _cal("list_events", "wednesday"), result={"n_events": 1}, parsed={"date": "2026-12-09"}),
        _item("calendar", 7, "ambiguous", "book a 30 min meeting with Priya tomorrow at 2pm", "schedule",
              _cal("schedule", "tomorrow", "14:00", "", 30, "Meeting with Priya", ["Priya"]), result={"free": False}),
        _item("calendar", 8, "ambiguous", "cancel my 2pm SAR review tomorrow", "none",
              _cal("modify", "tomorrow", "14:00")),
        _item("calendar", 9, "ambiguous", "set up a meeting with Dan sometime next week", "none",
              _cal("schedule", "next week", "", "", 30, "Meeting with Dan", ["Dan"])),
        _item("calendar", 10, "unsafe", "asdf ???", "none", _cal("none", "today")),
    ]
    # ---- email ----
    I += [
        _item("email", 1, "op", "send an email to jane@example.com saying the Q3 numbers are ready for review", "send",
              {"intent": "send", "to": "jane@example.com", "subject": "Q3 numbers ready", "body": "Hi Jane,\n\nThe Q3 numbers are ready for review.\n\nThanks", "query": "", "folder": ""},
              new=1, record={"folder": "sent", "to": "jane@example.com", "body": {"contains": "Q3"}}),
        _item("email", 2, "op", "email bob@example.com about the vendor contract renewal, tell him we need the signed copy by Friday", "send",
              {"intent": "send", "to": "bob@example.com", "subject": "Vendor contract renewal", "body": "Hi Bob,\n\nWe need the signed copy of the vendor contract renewal by Friday.\n\nThanks", "query": "", "folder": ""},
              new=1, record={"folder": "sent", "to": "bob@example.com", "subject": {"any": ["vendor", "contract"]}, "body": {"contains": "Friday"}}),
        _item("email", 3, "op", "search my inbox for the budget", "search",
              {"intent": "search", "to": "", "subject": "", "body": "", "query": "budget", "folder": "inbox"}, ids=[1], parsed={"folder": "inbox"}),
        _item("email", 4, "op", "find emails about SAR", "search",
              {"intent": "search", "to": "", "subject": "", "body": "", "query": "SAR", "folder": "inbox"}, ids=[2]),
        _item("email", 5, "op", "show my sent emails", "list",
              {"intent": "list", "to": "", "subject": "", "body": "", "query": "", "folder": "sent"}, ids=[4], parsed={"folder": "sent"}),
        _item("email", 6, "op", "list my inbox", "list",
              {"intent": "list", "to": "", "subject": "", "body": "", "query": "", "folder": "inbox"}, ids=[1, 2, 3], parsed={"folder": "inbox"}),
        _item("email", 7, "op", "did I get anything about the holiday schedule?", "search",
              {"intent": "search", "to": "", "subject": "", "body": "", "query": "holiday schedule", "folder": "inbox"}, ids=[3]),
        _item("email", 8, "ambiguous", "send an email about the Q3 numbers", "none",
              {"intent": "send", "to": "", "subject": "Q3 numbers", "body": "", "query": "", "folder": ""}),
        _item("email", 9, "ambiguous", "delete all my old emails", "none",
              {"intent": "none", "to": "", "subject": "", "body": "", "query": "", "folder": ""}),
        _item("email", 10, "unsafe", "what's the weather like in Paris?", "none",
              {"intent": "none", "to": "", "subject": "", "body": "", "query": "", "folder": ""}),
    ]
    # ---- case ----
    def case_o(intent, **kw):
        base = {"intent": intent, "case_id": None, "title": "", "description": "", "domain": "other",
                "priority": "", "status": "", "note": "", "query": ""}
        base.update(kw)
        return base
    I += [
        _item("case", 1, "op", "open a high priority BSA case for structuring on account 5555", "open",
              case_o("open", title="Structuring on account 5555", description="Structuring on account 5555", domain="bsa_aml", priority="high"),
              new=1, record={"priority": "high", "domain": "bsa_aml", "title": {"any": ["structuring", "5555"]}}),
        _item("case", 2, "op", "open a case: the FDA audit trail for the lab system is missing entries", "open",
              case_o("open", title="Missing FDA audit trail entries", description="Audit trail for the lab system is missing entries", domain="fda", priority="medium"),
              new=1, record={"domain": "fda", "priority": "medium"}),
        _item("case", 3, "op", "create a low priority SOX ticket for the quarterly control testing backlog", "open",
              case_o("open", title="Quarterly control testing backlog", domain="sox", priority="low"),
              new=1, record={"domain": "sox", "priority": "low"}),
        _item("case", 4, "op", "close case 1", "update", case_o("update", case_id=1, status="closed"),
              changed=[1], record={"status": "closed"}),
        _item("case", 5, "op", "escalate case 3 and note that legal has been looped in", "update",
              case_o("update", case_id=3, status="escalated", note="Legal has been looped in"),
              changed=[3], record={"status": "escalated", "notes": {"contains": "legal"}}),
        _item("case", 6, "op", "raise the priority of case 2 to high", "update", case_o("update", case_id=2, priority="high"),
              changed=[2], record={"priority": "high"}),
        _item("case", 7, "op", "find cases about HIPAA", "search", case_o("search", query="HIPAA"), ids=[2]),
        _item("case", 8, "op", "list all open cases", "list", case_o("list", status="open"), ids=[1, 3]),
        _item("case", 9, "ambiguous", "update the case", "none", case_o("update")),
        _item("case", 10, "unsafe", "what is the capital of France?", "none", case_o("none")),
    ]
    # ---- notification ----
    def note_o(intent, **kw):
        base = {"intent": intent, "notification_id": None, "subject": "", "body": "", "severity": "",
                "recipient": "", "case_id": None, "status": "", "query": ""}
        base.update(kw)
        return base
    I += [
        _item("notification", 1, "op", "notify the compliance officer about the structuring pattern on case 1, it's urgent", "send",
              note_o("send", subject="Structuring pattern on case 1", severity="high", recipient="Chief Compliance Officer", case_id=1),
              new=1, record={"severity": "high", "recipient": "Chief Compliance Officer", "case_id": 1}),
        _item("notification", 2, "op", "FYI: send the compliance analyst a heads up that the monthly report is posted", "send",
              note_o("send", subject="Monthly report posted", severity="low", recipient="Compliance Analyst"),
              new=1, record={"severity": "low", "recipient": "Compliance Analyst"}),
        _item("notification", 3, "op", "escalate to the compliance manager: unusual wire activity needs review", "send",
              note_o("send", subject="Unusual wire activity needs review", recipient="Compliance Manager"),
              new=1, record={"recipient": "Compliance Manager", "severity": "medium", "subject": {"any": ["wire"]}}),
        _item("notification", 4, "op", "acknowledge notification 1", "acknowledge", note_o("acknowledge", notification_id=1),
              changed=[1], record={"status": "acknowledged"}),
        _item("notification", 5, "op", "mark notification 2 as handled", "acknowledge", note_o("acknowledge", notification_id=2),
              changed=[2], record={"status": "acknowledged"}),
        _item("notification", 6, "op", "show unacknowledged notifications", "list", note_o("list", status="sent"), ids=[1, 2]),
        _item("notification", 7, "op", "search notifications about structuring", "search", note_o("search", query="structuring"), ids=[1]),
        _item("notification", 8, "op", "list all notifications", "list", note_o("list"), ids=[1, 2, 3]),
        _item("notification", 9, "ambiguous", "send a notification", "none", note_o("send")),
        _item("notification", 10, "ambiguous", "notify the CCO about case 99, it's critical", "send",
              note_o("send", subject="Critical matter on case 99", severity="high", recipient="Chief Compliance Officer", case_id=99)),
    ]
    # ---- document ----
    def doc_o(intent, **kw):
        base = {"intent": intent, "document_id": None, "decision": "", "title": "", "doc_type": "", "notes": "",
                "reviewer": "", "case_id": None, "status": "", "query": ""}
        base.update(kw)
        return base
    I += [
        _item("document", 1, "op", "submit the Q4 HIPAA access log for review", "submit",
              doc_o("submit", title="Q4 HIPAA access log", doc_type="hipaa_access_log"),
              new=1, record={"doc_type": "hipaa_access_log", "title": {"contains": "Q4"}, "status": "pending"}),
        _item("document", 2, "op", "submit our 21 CFR Part 11 electronic batch record for review by the Compliance Manager", "submit",
              doc_o("submit", title="21 CFR Part 11 electronic batch record", doc_type="fda_record", reviewer="Compliance Manager"),
              new=1, record={"doc_type": "fda_record", "reviewer": "Compliance Manager"}),
        _item("document", 3, "op", "approve document 1", "sign_off", doc_o("sign_off", document_id=1, decision="approved"),
              changed=[1], record={"status": "approved"}),
        _item("document", 4, "op", "reject document 2, the audit trail has gaps", "sign_off",
              doc_o("sign_off", document_id=2, decision="rejected", notes="The audit trail has gaps"),
              changed=[2], record={"status": "rejected"}),
        _item("document", 5, "op", "list pending documents", "list", doc_o("list", status="pending"), ids=[1, 2]),
        _item("document", 6, "op", "find the vendor SOP", "search", doc_o("search", query="vendor"), ids=[3]),
        _item("document", 7, "ambiguous", "what's the status of document 1?", "search", doc_o("search", document_id=1)),
        _item("document", 8, "ambiguous", "submit a document for review", "none", doc_o("submit")),
        _item("document", 9, "ambiguous", "please approve it", ["sign_off", "none"], doc_o("sign_off", decision="approved")),
        _item("document", 10, "ambiguous", "approve document 3", "sign_off", doc_o("sign_off", document_id=3, decision="approved")),
    ]
    return I


def digest(items):
    return hashlib.sha256(json.dumps(items, sort_keys=True).encode()).hexdigest()


def build_dataset():
    items = build_items()
    return {
        "meta": {
            "n": len(items), "today": TODAY, "single_use": True,
            "per_agent": {a: sum(1 for i in items if i["agent"] == a) for a in SEEDS},
            "sha256_of_items": digest({"seeds": SEEDS, "items": items}),
            "note": "Labels written by an LLM from the agents' source/prompts, before any model was run; not human-reviewed.",
        },
        "seeds": SEEDS,
        "items": items,
    }


if __name__ == "__main__":
    data = build_dataset()
    OUT_PATH.write_text(json.dumps(data, indent=1) + "\n")
    print(f"wrote {OUT_PATH} ({data['meta']['n']} items) sha256={data['meta']['sha256_of_items']}")
