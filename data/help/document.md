# Document agent: how to use it

What it does: tracks sign-off reviews of FDA records and HIPAA access logs in a local document-review tracker. You can submit a document for review, approve or reject (sign off) a pending review, search reviews, and list them. A review is pending, approved or rejected, and has a document type (FDA record, HIPAA access log or other) and a simulated reviewer role chosen by type unless you name one.

How to phrase requests: to submit, give the document title and optionally its type and reviewer. To sign off, give the review number and your decision, with a reason if rejecting. To look things up, ask for pending, approved or rejected reviews.

Example requests:
- "Submit the HIPAA access log for Q3 for review"
- "Approve document review 2"
- "Reject review 3, the signature is missing"
- "List pending reviews"
- "Which reviews are awaiting sign-off?"

Limits: local simulation only. Reviews are saved in a small file on this machine, the reviewers are fictional roles, and nothing goes into a real document-management system or to a regulator. A review that is already approved or rejected cannot be signed off again. To alert an officer about a review use the Notification agent.
