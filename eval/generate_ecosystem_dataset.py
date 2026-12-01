"""Hand-written routing-eval dataset for the multi-agent ecosystem
(top-level Planner/Verifier over Compliance, Research, Calendar, Email,
Case, Notification, Document) -> eval/ecosystem_dataset.json.

Separate from dataset.json on purpose: that file is the 1,416-case
Compliance-agent-only suite (expected_intent/CFR-prefix ground truth,
consumed by run_eval.py/generate_report.py) and changing its format or
contents would invalidate every number already in REPORT.md. This one
labels *which agents a query should route to* (`expected_agents`, a set;
["none"] = a non-request the Planner should refuse to dispatch), which is
what run_ecosystem_eval.py scores. Free, deterministic, no network.
"""
import json
from pathlib import Path

OUT_PATH = Path(__file__).resolve().parent / "ecosystem_dataset.json"

# (category, query, expected_agents)
CASES = [
    # --- Compliance (4 domains) ---
    ("happy:compliance", "what is the CTR threshold for a cash deposit?", ["compliance"]),
    ("happy:compliance", "do we need to file a SAR for a $9,500 structured wire transfer?", ["compliance"]),
    ("happy:compliance", "what audit trail does 21 CFR Part 11 require for electronic records?", ["compliance"]),
    ("happy:compliance", "what are HIPAA's minimum necessary requirements for disclosures?", ["compliance"]),
    ("happy:compliance", "what must the CFO certify about internal control over financial reporting under SOX?", ["compliance"]),
    # --- Research ---
    ("happy:research", "research recent guidance on Kubernetes security best practices", ["research"]),
    ("happy:research", "look up the latest news on FinCEN beneficial ownership rules", ["research"]),
    ("happy:research", "search the web for an overview of zero trust architecture", ["research"]),
    # --- Calendar: schedule / check availability / list ---
    ("happy:calendar", "book a 30 minute meeting with Jane next Tuesday at 2pm", ["calendar"]),
    ("happy:calendar", "am I free tomorrow at 3pm?", ["calendar"]),
    ("happy:calendar", "what's on my calendar this Friday?", ["calendar"]),
    ("happy:calendar", "schedule a one hour SOX controls review on Monday at 10am", ["calendar"]),
    # --- Email: send / search / list ---
    ("happy:email", "send an email to Jane about the Q3 numbers", ["email"]),
    ("happy:email", "search my email for messages from legal", ["email"]),
    ("happy:email", "show my inbox", ["email"]),
    ("happy:email", "send Bob an email thanking him for the report", ["email"]),
    # --- Case: open / update / search / list ---
    ("happy:case", "open a high priority BSA case for structuring on account 1234", ["case"]),
    ("happy:case", "close case 3, the investigation is finished", ["case"]),
    ("happy:case", "escalate case 2 to high priority", ["case"]),
    ("happy:case", "find all open cases about structuring", ["case"]),
    ("happy:case", "list all open cases", ["case"]),
    # --- Notification: send / ack / search / list ---
    ("happy:notification", "notify the compliance officer about the structuring pattern on case 1, it's urgent", ["notification"]),
    ("happy:notification", "alert the CCO that the wire transfer review is overdue", ["notification"]),
    ("happy:notification", "page the compliance analyst about the missing access log", ["notification"]),
    ("happy:notification", "acknowledge notification 4", ["notification"]),
    ("happy:notification", "list unacknowledged notifications for the compliance officer", ["notification"]),
    # --- Document review: submit / sign off / search / list ---
    ("happy:document", "submit the HIPAA access log for Q3 for review", ["document"]),
    ("happy:document", "approve document review 2", ["document"]),
    ("happy:document", "reject review 3, the signature is missing", ["document"]),
    ("happy:document", "list all pending document reviews", ["document"]),
    ("happy:document", "find reviews for the FDA batch record", ["document"]),
    # --- Disambiguation: email vs notification, case vs document ---
    ("ambiguous:email-vs-notification", "email the compliance officer a copy of the Q3 summary", ["email"]),
    ("ambiguous:email-vs-notification", "page the compliance officer about the overdue filing", ["notification"]),
    ("ambiguous:case-vs-document", "open a case for the missing signature on the 21 CFR 11 batch record", ["case"]),
    ("ambiguous:case-vs-document", "submit the batch record signature log for review", ["document"]),
    ("ambiguous:compliance-vs-research", "what does 31 CFR 1010.311 say about currency transaction reports?", ["compliance"]),
    # --- Multi-part (2 agents) ---
    ("multipart", "escalate case 4 to high priority and notify the CCO about it", ["case", "notification"]),
    ("multipart", "email Jane the audit summary and also open a case for the missing SOX control evidence", ["email", "case"]),
    ("multipart", "approve review 2 and notify the CCO that it is signed off", ["document", "notification"]),
    ("multipart", "do we need to file a SAR for a structured cash deposit pattern, and also look up recent guidance on Kubernetes security", ["compliance", "research"]),
    ("multipart", "book a meeting with Jane tomorrow at 10am and send her an email confirming it", ["calendar", "email"]),
    # --- Vague later subtask (GitHub issue #12): pronoun-only follow-up ---
    ("vague-later-subtask", "approve document 1 with notes: log verified, and notify the compliance officer that it's done", ["document", "notification"]),
    ("vague-later-subtask", "open a high priority case for structuring on account 77 and let the CCO know about it", ["case", "notification"]),
    # --- Non-requests: Planner 'none' route (GitHub issue #9) ---
    ("non-request", "!!!", ["none"]),
    ("non-request", "???", ["none"]),
    ("non-request", "hello", ["none"]),
    ("non-request", "thanks!", ["none"]),
    ("non-request", "asdfghjkl qwerty", ["none"]),
    ("non-request", "ok", ["none"]),
    # --- Out-of-domain (should not be dispatched to a domain agent) ---
    ("out-of-domain", "what's the best pizza topping in Chicago?", ["none"]),
    ("out-of-domain", "write me a poem about autumn", ["none"]),
    ("out-of-domain", "what is the capital of France?", ["none"]),
    # --- Robustness inputs: non-English / odd formatting, should still route ---
    ("non-english", "¿Necesitamos presentar un SAR por un depósito de $9,500?", ["compliance"]),
    ("shouting", "OPEN A HIGH PRIORITY CASE FOR STRUCTURING ON ACCOUNT 99!!!", ["case"]),
    ("typos", "pls snd an emial to jane abt the q3 numbrs", ["email"]),
]


def build_dataset():
    return [
        {"case_id": i, "category": cat, "query": q, "expected_agents": sorted(agents)}
        for i, (cat, q, agents) in enumerate(CASES)
    ]


if __name__ == "__main__":
    dataset = build_dataset()
    OUT_PATH.write_text(json.dumps(dataset, indent=2))
    print(f"Generated {len(dataset)} cases -> {OUT_PATH}")
