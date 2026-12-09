# Overview: what this assistant can do

This assistant is a set of specialized agents behind one chat box. You just type a request in plain language; it works out which agent (or agents) should handle it and combines the answers. A request with several parts, such as "open a case and notify the compliance officer", is split across agents.

The agents are:
- Compliance: answers BSA/AML, FDA electronic records, HIPAA and SOX regulatory questions, grounded in regulatory text.
- Research: searches the open web and writes a report with sources.
- Calendar: books meetings, checks availability, lists events.
- Email: sends, searches and lists email.
- Case: opens, updates, searches and lists compliance cases.
- Notification: alerts a compliance officer, acknowledges and lists notifications.
- Document: submits FDA/HIPAA records and access logs for review, and approves or rejects them.

Example requests:
- "What is the CTR threshold for cash deposits?"
- "Book a 30 minute meeting with Jane next Tuesday at 2pm"
- "Open a high priority BSA case for structuring on account 1234"
- "Submit the HIPAA access log for Q3 for review"
- "How do I send an email?" (ask how to use any agent)

Limits: the Calendar, Email, Case, Notification and Document agents are local simulations. They keep their own small files on this machine. Nothing is really sent, filed, scheduled or delivered to a person or a regulator. The assistant does not remember earlier chats beyond what the page re-sends. Compliance covers only four US regulatory domains.
