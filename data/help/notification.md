# Notification agent: how to use it

What it does: keeps a log of alerts to a simulated compliance officer. It can send a notification, acknowledge one, search notifications, and list them. If you do not name a recipient, the notification is routed by severity: low goes to the Compliance Analyst, medium to the Compliance Manager, and high to the Chief Compliance Officer.

How to phrase requests: say what to notify about and how urgent it is (low, medium or high, or words like "urgent"). You can mention a case number to link it. To acknowledge one, give its number.

Example requests:
- "Notify the compliance officer about the structuring pattern on case 1, it's urgent"
- "Alert the compliance manager that the audit log review is overdue"
- "Acknowledge notification 2"
- "List unacknowledged notifications"
- "Search notifications for structuring"

Limits: local simulation only. The recipients are fictional roles and entries are saved in a small file on this machine; nothing is delivered by email, text or pager. To email a named person use the Email agent, and to change a case's status use the Case agent. A notification with no subject is turned back with a prompt.
