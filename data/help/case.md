# Case agent: how to use it

What it does: tracks compliance cases (tickets), for example a suspicious-activity investigation, in a local case tracker. It can open a case, update one, search cases, and list them. A case has a title, a domain (BSA/AML, FDA, HIPAA, SOX or other), a priority (low, medium, high) and a status (open, in review, escalated, closed), plus notes.

How to phrase requests: for a new case give a title and optionally a priority and domain. To change a case, name its number and the change: a new status, a new priority, or a note. Asking "how do I add a case" gets a usage reminder.

Example requests:
- "Open a high priority BSA case for structuring on account 1234"
- "Escalate case 3 and note it was referred to the compliance officer"
- "Close case 2"
- "Add a note to case 1: customer documents received"
- "List open cases" or "Search cases for structuring"

Limits: local simulation only. Cases are saved in a small file on this machine; nothing is filed with a regulator or any real case-management system. Escalating changes the status value only; to alert someone use the Notification agent. A case with no title, or an update with no case number, is turned back with a prompt.
