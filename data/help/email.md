# Email agent: how to use it

What it does: works with your own local mailbox. It can send an email, search your inbox and sent folder, and list recent email. When you ask for a send, it drafts a subject and body from your request.

How to phrase requests: name the recipient and what the email should say. For searching, give a word or topic to look for, or say "list my emails" to see recent ones.

Example requests:
- "Send Jane an email about the Q3 numbers"
- "Email the compliance team that the audit is moved to Friday"
- "Search my inbox for messages about the SAR filing"
- "What did my email to Sam say?"
- "List my recent emails"

Limits: this is a local simulation. Messages are written to a small file on this machine; nothing is delivered to a real mailbox and there is no real email account or login. It does not invent a recipient or details you did not give, and it cannot attach files. A request with no recipient or no content is turned back with a prompt to add them.
