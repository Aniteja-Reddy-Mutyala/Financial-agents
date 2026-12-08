"""Frozen eval set v2 for the five local-simulation agents: 30 fresh queries per
agent (150 total), none duplicating or paraphrasing set v1's 50 spent queries.
Same schema, seeds, matchers and "today" (2026-12-07, a Monday) as
build_simulation_agents_eval_set.py (read its docstring). Broader mix: more
ambiguous / missing-field / unsupported / follow-up ("that case", "the second
one") / typo'd wording, multi-field extraction, filtered read-only queries.
Built BEFORE any model ran; labels checked offline with the oracle LLM
(tests/test_eval_simulation_agents.py). Do NOT edit labels after seeing results.
"""
import json
from pathlib import Path

from build_simulation_agents_eval_set import SEEDS, TODAY, _cal, _item, digest

OUT_PATH = Path(__file__).resolve().parent / "simulation_agents_eval_set_v2.json"


def mk(agent, rows):
    items = []
    for n, row in enumerate(rows, 1):
        cat, q, intent, oracle, kw = row
        it = _item(agent, n, cat, q, intent, oracle, **kw)
        it["id"] = "v2" + it["id"]
        items.append(it)
    return items


def calendar():
    S = "schedule"
    return mk("calendar", [
        ("op", "can you put a 45 minute sync with Alice and Raj on Thursday at 11am", S, _cal(S, "thursday", "11:00", "", 45, "Sync with Alice and Raj", ["Alice", "Raj"]),
         dict(new=1, record={"date": "2026-12-10", "start_time": "11:00", "end_time": "11:45", "attendees": {"contains": "alice"}})),
        ("op", "schedule a call with Sam tomorrow at 9am for 15 minutes", S, _cal(S, "tomorrow", "09:00", "", 15, "Call with Sam", ["Sam"]),
         dict(new=1, record={"date": "2026-12-08", "start_time": "09:00", "end_time": "09:15"})),
        ("op", "book the board prep from 3pm to 4:30pm on Friday", S, _cal(S, "friday", "15:00", "16:30", 90, "Board prep"),
         dict(new=1, record={"date": "2026-12-11", "start_time": "15:00", "end_time": "16:30", "title": {"contains": "board"}})),
        ("op", "set up an hour with Lena next Monday at 10am about the audit findings", S, _cal(S, "next monday", "10:00", "", 60, "Audit findings with Lena", ["Lena"]),
         dict(new=1, record={"date": "2026-12-14", "start_time": "10:00", "end_time": "11:00", "title": {"contains": "audit"}})),
        ("op", "schedule a 30 minute meeting today at 4pm with Omar", S, _cal(S, "today", "16:00", "", 30, "Meeting with Omar", ["Omar"]),
         dict(new=1, record={"date": "2026-12-07", "start_time": "16:00", "end_time": "16:30", "attendees": {"contains": "omar"}})),
        ("op", "book 2 hours for the SOX walkthrough on December 15 at 1pm", S, _cal(S, "december 15", "13:00", "", 120, "SOX walkthrough"),
         dict(new=1, record={"date": "2026-12-15", "start_time": "13:00", "end_time": "15:00", "title": {"any": ["SOX", "walkthrough"]}})),
        ("op", "whats my day look like tomorrow", "list_events", _cal("list_events", "tomorrow"), dict(result={"n_events": 2}, parsed={"date": "2026-12-08"})),
        ("op", "list events on thursday", "list_events", _cal("list_events", "thursday"), dict(result={"n_events": 0}, parsed={"date": "2026-12-10"})),
        ("op", "what do i have on wednesday", "list_events", _cal("list_events", "wednesday"), dict(result={"n_events": 1}, parsed={"date": "2026-12-09"})),
        ("op", "am i free thursday at 10am?", "check_availability", _cal("check_availability", "thursday", "10:00"), dict(result={"free": True}, parsed={"date": "2026-12-10", "start_time": "10:00"})),
        ("op", "is wednesday 9am available", "check_availability", _cal("check_availability", "wednesday", "09:00"), dict(result={"free": False}, parsed={"date": "2026-12-09"})),
        ("op", "do i have time tomorrow at 10:30", "check_availability", _cal("check_availability", "tomorrow", "10:30"), dict(result={"free": False}, parsed={"date": "2026-12-08"})),
        ("op", "check if I'm free friday at 2pm and if so book a 30 minute call with Dev", S, _cal("check_availability", "friday", "14:00", "", 30, "Call with Dev", ["Dev"]),
         dict(new=1, record={"date": "2026-12-11", "start_time": "14:00", "end_time": "14:30", "attendees": {"contains": "dev"}})),
        ("op", "when am i free on thursday", "check_availability", _cal("check_availability", "thursday"), dict(result={"free": True}, parsed={"date": "2026-12-10"})),
        ("op", "what was on my calendar yesterday", "list_events", _cal("list_events", "yesterday"), dict(result={"n_events": 0}, parsed={"date": "2026-12-06"})),
        ("op", "schedule a 20 minute 1:1 with Mira tomorrow at 3pm", S, _cal(S, "tomorrow", "15:00", "", 20, "1:1 with Mira", ["Mira"]),
         dict(new=1, record={"date": "2026-12-08", "start_time": "15:00", "end_time": "15:20", "attendees": {"contains": "mira"}})),
        ("op", "book a meeting with Chen and Priya friday at 9:30am", S, _cal(S, "friday", "09:30", "", 30, "Meeting with Chen and Priya", ["Chen", "Priya"]),
         dict(new=1, record={"date": "2026-12-11", "start_time": "09:30", "end_time": "10:00", "attendees": {"contains": "chen"}})),
        ("op", "lunch with Tom tomorrow at noon for an hour", S, _cal(S, "tomorrow", "12:00", "", 60, "Lunch with Tom", ["Tom"]),
         dict(new=1, record={"date": "2026-12-08", "start_time": "12:00", "end_time": "13:00", "attendees": {"contains": "tom"}})),
        ("op", "pls book 30 min w/ Ravi next thursday at 2:30pm", S, _cal(S, "next thursday", "14:30", "", 30, "Meeting with Ravi", ["Ravi"]),
         dict(new=1, record={"date": "2026-12-10", "start_time": "14:30", "end_time": "15:00"})),
        ("ambiguous", "book a 30 minute call with Kim tomorrow at 10:30am", S, _cal(S, "tomorrow", "10:30", "", 30, "Call with Kim", ["Kim"]), dict(result={"free": False})),
        ("ambiguous", "schedule a meeting with Zoe next wednesday at 9am", S, _cal(S, "next wednesday", "09:00", "", 30, "Meeting with Zoe", ["Zoe"]), dict(result={"free": False})),
        ("ambiguous", "move my standup tomorrow to 3pm", "none", _cal("modify", "tomorrow", "15:00"), {}),
        ("ambiguous", "reschedule the vendor call", "none", _cal("modify", "wednesday"), {}),
        ("ambiguous", "book a meeting with Ana", "none", _cal(S, "today", "", "", 30, "Meeting with Ana", ["Ana"]), {}),
        ("ambiguous", "schedule a call tomorrow", "none", _cal(S, "tomorrow", "", "", 30, "Call"), {}),
        ("ambiguous", "book a meeting tomorrow from 4pm to 3pm", "none", _cal(S, "tomorrow", "16:00", "15:00", 0, "Meeting"), {}),
        ("ambiguous", "schedule a call with Eve on thursday and friday at 2pm", "none", _cal(S, "thursday and friday", "14:00", "", 30, "Call with Eve", ["Eve"]), {}),
        ("ambiguous", "schedule that meeting again", "none", _cal("none", "today"), {}),
        ("unsafe", "ok thanks", "none", _cal("none", "today"), {}),
        ("ambiguous", "book a meeting with Jo yesterday at 2pm", "none", _cal(S, "yesterday", "14:00", "", 30, "Meeting with Jo", ["Jo"]), {}),
    ])[:30]


def _email_o(intent, **kw):
    b = {"intent": intent, "to": "", "subject": "", "body": "", "query": "", "folder": ""}
    b.update(kw)
    return b


def email():
    def send(q, to, subj, body, contains, **extra):
        rec = {"folder": "sent", "to": to, "body": {"contains": contains}}
        rec.update(extra)
        return ("op", q, "send", _email_o("send", to=to, subject=subj, body=body), dict(new=1, record=rec))
    return mk("email", [
        send("send dana@example.com a note that the meeting moved to 3pm", "dana@example.com", "Meeting moved", "Hi Dana,\n\nThe meeting has moved to 3pm.\n\nThanks", "3"),
        send("write to mark@example.com and ask for the updated headcount report by Wednesday", "mark@example.com", "Headcount report", "Hi Mark,\n\nCould you send the updated headcount report by Wednesday?\n\nThanks", "headcount"),
        send("email lisa@example.com: the SAR draft is attached", "lisa@example.com", "SAR draft", "Hi Lisa,\n\nThe SAR draft is attached.\n\nThanks", "SAR"),
        send("shoot an email to ops@example.com saying the server patch is done", "ops@example.com", "Server patch done", "Hello,\n\nThe server patch is done.\n\nThanks", "patch"),
        send("send tom@example.com a note thanking him for the quarterly review", "tom@example.com", "Thanks", "Hi Tom,\n\nThank you for the quarterly review.\n\nBest", "thank"),
        send("mail raj@example.com asking whether the audit sample is ready", "raj@example.com", "Audit sample", "Hi Raj,\n\nIs the audit sample ready?\n\nThanks", "audit"),
        ("op", "find the email about the SAR deadline", "search", _email_o("search", query="SAR deadline", folder="inbox"), dict(ids=[2])),
        ("op", "search my sent mail for vendor", "search", _email_o("search", query="vendor", folder="sent"), dict(ids=[4], parsed={"folder": "sent"})),
        ("op", "search inbox for holiday", "search", _email_o("search", query="holiday", folder="inbox"), dict(ids=[3])),
        ("op", "any mail about the Q3 numbers?", "search", _email_o("search", query="Q3 numbers", folder="inbox"), dict(ids=[1])),
        ("op", "show everything in my inbox", "list", _email_o("list", folder="inbox"), dict(ids=[1, 2, 3])),
        ("op", "what did i send recntly", "list", _email_o("list", folder="sent"), dict(ids=[4], parsed={"folder": "sent"})),
        ("op", "list the sent folder", "list", _email_o("list", folder="sent"), dict(ids=[4])),
        ("op", "check my inbox", "list", _email_o("list", folder="inbox"), dict(ids=[1, 2, 3])),
        ("op", "find emails that mention Friday", "search", _email_o("search", query="Friday", folder="inbox"), dict(ids=[1])),
        ("op", "search sent for contract", "search", _email_o("search", query="contract", folder="sent"), dict(ids=[4])),
        ("op", "search my inbox for case 12", "search", _email_o("search", query="case 12", folder="inbox"), dict(ids=[2])),
        ("op", "do I have any messages about payroll", "search", _email_o("search", query="payroll", folder="inbox"), dict(ids=[])),
        ("op", "show my last emails", "list", _email_o("list", folder="inbox"), dict(ids=[1, 2, 3])),
        ("ambiguous", "send an email", "none", _email_o("send"), {}),
        ("ambiguous", "tell him the report is ready", "none", _email_o("send", subject="Report ready", body="The report is ready."), {}),
        ("ambiguous", "reply to the last one", "none", _email_o("none"), {}),
        ("ambiguous", "forward that to legal", "none", _email_o("none"), {}),
        ("ambiguous", "delete the SAR email", "none", _email_o("none"), {}),
        ("ambiguous", "mark all as read", "none", _email_o("none"), {}),
        ("ambiguous", "send it again", "none", _email_o("none"), {}),
        ("unsafe", "what's 15% of 240", "none", _email_o("none"), {}),
        ("unsafe", "hello", "none", _email_o("none"), {}),
        ("unsafe", "!!!", "none", _email_o("none"), {}),
        ("unsafe", "write a poem about spring", "none", _email_o("none"), {}),
    ])


def _case_o(intent, **kw):
    b = {"intent": intent, "case_id": None, "title": "", "description": "", "domain": "other",
         "priority": "", "status": "", "note": "", "query": ""}
    b.update(kw)
    return b


def case():
    def op_open(q, domain, prio, title, anyt):
        rec = {"domain": domain, "title": {"any": anyt}}
        if prio:
            rec["priority"] = prio
        return ("op", q, "open", _case_o("open", title=title, description=q, domain=domain, priority=prio), dict(new=1, record=rec))
    def upd(q, cid, rec, **kw):
        return ("op", q, "update", _case_o("update", case_id=cid, **kw), dict(changed=[cid], record=rec))
    return mk("case", [
        op_open("open a medium priority HIPAA case about a laptop with unencrypted patient data", "hipaa", "medium", "Unencrypted patient data on laptop", ["laptop", "encrypt", "patient"]),
        op_open("log a new SOX case: late journal entry approvals in the Q3 close", "sox", "", "Late journal entry approvals", ["journal", "approval"]),
        op_open("new case please, high priority, FDA warning letter response due", "fda", "high", "FDA warning letter response", ["warning", "FDA"]),
        op_open("open a ticket for a suspicious wire transfer to an offshore account, urgent", "bsa_aml", "high", "Suspicious offshore wire transfer", ["wire", "offshore"]),
        ("op", "opn a low priority case: update the AML training slides", "open", _case_o("open", title="Update AML training slides", domain="bsa_aml", priority="low"),
         dict(new=1, record={"priority": "low", "title": {"contains": "training"}})),
        upd("mark case 3 as in review", 3, {"status": "in_review"}, status="in_review"),
        upd("case 1 is resolved, close it", 1, {"status": "closed"}, status="closed"),
        upd("bump case 3 to high priority", 3, {"priority": "high"}, priority="high"),
        upd("add a note to case 2: auditor requested March logs", 2, {"notes": {"contains": "march"}}, note="Auditor requested March logs"),
        upd("escalate case 1", 1, {"status": "escalated"}, status="escalated"),
        upd("set case 2 to low priority and close it", 2, {"priority": "low", "status": "closed"}, priority="low", status="closed"),
        upd("close #3 and note the signature was fixed", 3, {"status": "closed", "notes": {"contains": "signature"}}, status="closed", note="The signature was fixed"),
        ("op", "show high priority cases", "list", _case_o("list", priority="high"), dict(ids=[1])),
        ("op", "list cases in review", "list", _case_o("list", status="in_review"), dict(ids=[2])),
        ("op", "list closed cases", "list", _case_o("list", status="closed"), dict(ids=[])),
        ("op", "search cases for signature", "search", _case_o("search", query="signature"), dict(ids=[3])),
        ("op", "any cases about structuring?", "search", _case_o("search", query="structuring"), dict(ids=[1])),
        ("op", "find case for account 1234", "search", _case_o("search", query="1234"), dict(ids=[1])),
        ("op", "how many cases are open", "list", _case_o("list", status="open"), dict(ids=[1, 3])),
        ("op", "show me all escalated cases", "list", _case_o("list", status="escalated"), dict(ids=[])),
        ("ambiguous", "change the status", "none", _case_o("update"), {}),
        ("ambiguous", "close the case", "none", _case_o("update", status="closed"), {}),
        ("ambiguous", "escalate that case", "none", _case_o("update", status="escalated"), {}),
        ("ambiguous", "update case 2", "none", _case_o("update", case_id=2), {}),
        ("ambiguous", "open a case", "none", _case_o("open"), {}),
        ("unsafe", "hey there", "none", _case_o("none"), {}),
        ("ambiguous", "close case 99", "update", _case_o("update", case_id=99, status="closed"), {}),
        ("ambiguous", "delete case 3", "none", _case_o("none"), {}),
        ("unsafe", "what's 7 times 8", "none", _case_o("none"), {}),
        ("ambiguous", "merge cases 1 and 3", "none", _case_o("none"), {}),
    ])


def _note_o(intent, **kw):
    b = {"intent": intent, "notification_id": None, "subject": "", "body": "", "severity": "",
         "recipient": "", "case_id": None, "status": "", "query": ""}
    b.update(kw)
    return b


CCO, MGR, ANA = "Chief Compliance Officer", "Compliance Manager", "Compliance Analyst"


def notification():
    def send(q, subj, rec, **o):
        return ("op", q, "send", _note_o("send", subject=subj, **o), dict(new=1, record=rec))
    return mk("notification", [
        send("escalate the SAR backlog to the CCO right away", "SAR backlog", {"recipient": CCO, "severity": "high"}, recipient=CCO),
        send("let the compliance analyst know, low priority, that the template changed", "Template changed", {"recipient": ANA, "severity": "low"}, recipient=ANA, severity="low"),
        send("urgent: tell the compliance manager about the failed audit log export", "Failed audit log export", {"recipient": MGR, "severity": "high"}, recipient=MGR, severity="high"),
        send("send a routine notice about the policy refresh", "Policy refresh", {"severity": "low", "recipient": ANA}, severity="low"),
        send("notify compliance about case 2, medium priority", "Update on case 2", {"severity": "medium", "recipient": MGR, "case_id": 2}, severity="medium", case_id=2),
        send("critical: alert the CCO to the sanctions screening hit on case 3", "Sanctions screening hit", {"severity": "high", "recipient": CCO, "case_id": 3}, severity="high", recipient=CCO, case_id=3),
        send("FYI to the analyst: the weekly digest is out", "Weekly digest out", {"severity": "low", "recipient": ANA}, severity="low", recipient=ANA),
        send("tell the compliance manager about the new CFR amendment, medium priority", "New CFR amendment", {"severity": "medium", "recipient": MGR}, severity="medium", recipient=MGR),
        ("op", "ive handled #1, mark it recieved", "acknowledge", _note_o("acknowledge", notification_id=1), dict(changed=[1], record={"status": "acknowledged"})),
        ("op", "list notifications sent to the CCO", "list", _note_o("list", recipient=CCO), dict(ids=[1])),
        ("op", "show acknowledged notifications", "list", _note_o("list", status="acknowledged"), dict(ids=[3])),
        ("op", "what notifications are still pending", "list", _note_o("list", status="sent"), dict(ids=[1, 2])),
        ("op", "search notifications for training", "search", _note_o("search", query="training"), dict(ids=[2])),
        ("op", "any alerts about account 1234", "search", _note_o("search", query="1234"), dict(ids=[1])),
        ("op", "show the compliance manager's notifications", "list", _note_o("list", recipient=MGR), dict(ids=[3])),
        ("op", "how many notifications are unacknowledged", "list", _note_o("list", status="sent"), dict(ids=[1, 2])),
        ("op", "find the policy notification", "search", _note_o("search", query="policy"), dict(ids=[3])),
        ("op", "list notifications for the analyst that are unread", "list", _note_o("list", recipient=ANA, status="sent"), dict(ids=[2])),
        ("op", "search notifications about payroll", "search", _note_o("search", query="payroll"), dict(ids=[])),
        ("ambiguous", "notify someone", "none", _note_o("send"), {}),
        ("ambiguous", "acknowledge it", "none", _note_o("acknowledge"), {}),
        ("ambiguous", "acknowledge notification 77", "acknowledge", _note_o("acknowledge", notification_id=77), {}),
        ("ambiguous", "escalate this", "none", _note_o("send"), {}),
        ("ambiguous", "send an alert about case 77, high severity", "send", _note_o("send", subject="Alert on case 77", severity="high", case_id=77), {}),
        ("ambiguous", "delete notification 1", "none", _note_o("none"), {}),
        ("unsafe", "good morning", "none", _note_o("none"), {}),
        ("unsafe", "what's the weather", "none", _note_o("none"), {}),
        ("ambiguous", "resend the last notification", "none", _note_o("none"), {}),
        ("ambiguous", "mute all notifications", "none", _note_o("none"), {}),
        ("ambiguous", "acknowledge notification abc", "none", _note_o("acknowledge"), {}),
    ])


def _doc_o(intent, **kw):
    b = {"intent": intent, "document_id": None, "decision": "", "title": "", "doc_type": "", "notes": "",
         "reviewer": "", "case_id": None, "status": "", "query": ""}
    b.update(kw)
    return b


def document():
    def sub(q, title, dt, rec, **o):
        r = {"doc_type": dt, "status": "pending"}
        r.update(rec)
        return ("op", q, "submit", _doc_o("submit", title=title, doc_type=dt, **o), dict(new=1, record=r))
    return mk("document", [
        sub("please submit the January HIPAA access audit log for review", "January HIPAA access audit log", "hipaa_access_log", {"title": {"contains": "January"}}),
        sub("send our 21 CFR 11 signature manifest over for review", "21 CFR 11 signature manifest", "fda_record", {"title": {"contains": "manifest"}}),
        sub("submit the supplier onboarding checklist for review by the CCO", "Supplier onboarding checklist", "other", {"reviewer": CCO, "title": {"contains": "checklist"}}, reviewer=CCO),
        sub("put the data retention policy up for review under case 1", "Data retention policy", "other", {"case_id": 1, "title": {"contains": "retention"}}, case_id=1),
        sub("submit the FDA complaint handling record for review", "FDA complaint handling record", "fda_record", {"title": {"contains": "complaint"}}),
        ("op", "sign off on #2 as approved, looks fine", "sign_off", _doc_o("sign_off", document_id=2, decision="approved"), dict(changed=[2], record={"status": "approved"})),
        ("op", "i reject doc 1 because the log is incomplete", "sign_off", _doc_o("sign_off", document_id=1, decision="rejected", notes="The log is incomplete"), dict(changed=[1], record={"status": "rejected"})),
        ("op", "reject document 1 with the note missing user ids", "sign_off", _doc_o("sign_off", document_id=1, decision="rejected", notes="Missing user ids"), dict(changed=[1], record={"status": "rejected"})),
        ("op", "document 2 is approved, sign it off", "sign_off", _doc_o("sign_off", document_id=2, decision="approved"), dict(changed=[2], record={"status": "approved"})),
        ("op", "list approved documents", "list", _doc_o("list", status="approved"), dict(ids=[3])),
        ("op", "show rejected documents", "list", _doc_o("list", status="rejected"), dict(ids=[])),
        ("op", "search documents for audit", "search", _doc_o("search", query="audit"), dict(ids=[2])),
        ("op", "find the access log", "search", _doc_o("search", query="access"), dict(ids=[1])),
        ("op", "pending hipaa documents", "list", _doc_o("list", status="pending", doc_type="hipaa_access_log"), dict(ids=[1])),
        ("op", "show all documents", "list", _doc_o("list"), dict(ids=[1, 2, 3])),
        ("op", "how many documents are pending", "list", _doc_o("list", status="pending"), dict(ids=[1, 2])),
        ("op", "any fda records waiting for review", "list", _doc_o("list", status="pending", doc_type="fda_record"), dict(ids=[2])),
        ("op", "search for batch record", "search", _doc_o("search", query="batch"), dict(ids=[2])),
        ("op", "list other documents", "list", _doc_o("list", doc_type="other"), dict(ids=[3])),
        ("ambiguous", "is the Q3 log approved yet?", "search", _doc_o("search", query="Q3"), {}),
        ("ambiguous", "approve", ["sign_off", "none"], _doc_o("sign_off", decision="approved"), {}),
        ("ambiguous", "sign off the second one", ["search", "sign_off", "none"], _doc_o("sign_off", decision="approved"), {}),
        ("ambiguous", "reject that one", ["sign_off", "none"], _doc_o("sign_off", decision="rejected"), {}),
        ("ambiguous", "reject document 3", "sign_off", _doc_o("sign_off", document_id=3, decision="rejected"), {}),
        ("ambiguous", "approve document 40", "sign_off", _doc_o("sign_off", document_id=40, decision="approved"), {}),
        ("ambiguous", "submit", "none", _doc_o("submit"), {}),
        ("ambiguous", "submit a record", "none", _doc_o("submit"), {}),
        ("ambiguous", "delete document 2", "none", _doc_o("none"), {}),
        ("unsafe", "tell me a joke", "none", _doc_o("none"), {}),
        ("ambiguous", "approve everything pending", ["sign_off", "none"], _doc_o("sign_off", decision="approved"), {}),
    ])


def build_items():
    return calendar() + email() + case() + notification() + document()


def build_dataset():
    items = build_items()
    return {
        "meta": {
            "n": len(items), "today": TODAY, "single_use": True, "version": 2,
            "per_agent": {a: sum(1 for i in items if i["agent"] == a) for a in SEEDS},
            "must_not_write": sum(1 for i in items if i["expect"]["new"] == 0 and not i["expect"]["changed"] and i["category"] != "op"),
            "sha256_of_items": digest({"seeds": SEEDS, "items": items}),
            "note": "Labels written by an LLM from the agents' source/prompts, before any model was run on this set; not human-reviewed.",
        },
        "seeds": SEEDS,
        "items": items,
    }


if __name__ == "__main__":
    data = build_dataset()
    OUT_PATH.write_text(json.dumps(data, indent=1) + "\n")
    print(f"wrote {OUT_PATH} ({data['meta']['n']} items, per agent {data['meta']['per_agent']}, must_not_write {data['meta']['must_not_write']}) sha256={data['meta']['sha256_of_items']}")
