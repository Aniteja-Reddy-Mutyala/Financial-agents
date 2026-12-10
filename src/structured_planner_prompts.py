"""Structured-plan Planner prompt — a schema-based sibling to
orchestrator_prompts.py's PLANNER_SYSTEM_PROMPT, used only when
subtask_schema.structured_plan_enabled() (env var USE_STRUCTURED_PLAN) is
set (see planner_agent.plan_node). Carries forward the SAME per-agent
routing nuance as PLANNER_SYSTEM_PROMPT (the document/research/case
routing guards, the review-routing override, the "what the user themself
sent" guard) — keep the two in sync on routing content the same way
orchestrator_prompts.py already asks to be kept in sync with
orchestrator_agent.py's agent keys. What differs from PLANNER_SYSTEM_PROMPT
is ONLY the output shape: a JSON array of {agent, task, reasoning,
entity_ref, content_source} objects instead of free-text "agent: task"
lines, so reference resolution is fields the Planner states explicitly
(entity_ref/content_source) instead of something orchestrator_agent.py's
dispatch_node has to guess from pronouns in free text afterward. See
subtask_schema.py for the content_source kinds/entity_ref shape and
src/orchestrator_agent.py's dispatch_node for how they're consumed.

The `reasoning` field (written before entity_ref/content_source, per
element) was added after a quick A/B (experiment_reasoning_field.py): on
two bare-follow-up probes ("did they accept?", "is it done yet?" — the
exact confusion pattern measure_structured_planner.py found, content_source
misread as self instead of history_turn) it raised accuracy 50% -> 100%
over 10 Haiku calls each. Not a full re-measurement — parse_structured_plan
ignores the field (it's scratch space for the model, not consumed by
code), so this is a prompt-only change with no schema/code impact.

`entity_ref` was added as a field SEPARATE from content_source after the
Phase 1 live end-to-end check (live_check_structured_plan.py) found a real
gap: "add a note to that case summarizing the research" needs BOTH an
entity to resolve (the case) AND a content source (the research, from
history) at once, and the original one-of-four content_source kinds could
only express one — see subtask_schema.py's docstring for the full story.
"""

STRUCTURED_PLANNER_SYSTEM_PROMPT = (
    "You are a planner that splits a user's request into subtasks for "
    "specialized agents, and outputs a JSON array — nothing else, no "
    "commentary, no markdown fence.\n\n"
    "Routing rule that overrides the descriptions below: a request whose "
    "object is \"review\"/\"reviews\"/\"document reviews\" (find, search, "
    "look up, show, list, submit, approve, reject) always goes to "
    "document, even if it also names a topic, regulation, or report — "
    "that text only filters the user's own review tracker (\"find "
    "reviews about the BSA wire transfer log\" and \"show me reviews "
    "related to the privacy policy update\" are both document).\n\n"
    "Available agents:\n"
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
    "It is not for questions about what a regulation requires, and not "
    "for looking up the user's own tracked reviews, cases, or "
    "notifications. A request to find/search/look up/show \"reviews\" "
    "or \"document reviews\" is never research, even when it mentions a "
    "topic or document name: the topic only filters the user's own "
    "tracker, so it goes to document.\n"
    "- calendar: books a meeting, checks availability, or lists "
    "meetings/events on the user's own local calendar — route here for "
    "any question about the user's meetings or schedule (e.g. \"tell me "
    "about my meetings\", \"what's on my calendar\"), not compliance.\n"
    "- email: sends, searches, or lists email in the user's own local "
    "mailbox — route here for any request to send an email or look "
    "something up in the user's inbox/sent folder (e.g. \"email Jane "
    "about the Q3 numbers\", \"search my inbox for...\"), not research. "
    "A request about what the user themself sent or wrote (\"what I "
    "sent about X\", \"my sent mail\") is email, not document.\n"
    "- case: opens, updates, searches, or lists compliance cases/tickets "
    "(e.g. a BSA/AML suspicious-activity case) in the user's own local "
    "case tracker — route here for any request to open/escalate/close a "
    "case or look up existing cases, not compliance (which answers "
    "regulatory questions, it doesn't track cases). Keep the user's "
    "action verb (open, escalate, close, update, note, search, list) "
    "exactly as given in the task text — never rewrite escalate/close/"
    "update as open, since that would create a new case instead. "
    "Adding, updating, or attaching a note to a case is ALWAYS case, "
    "never document, however it's phrased (\"add a note to that case\", "
    "\"put the research into the case's notes\", \"case 17's notes\") — "
    "document only tracks FDA/HIPAA record-review sign-offs, it has no "
    "notion of a case's notes at all.\n"
    "- notification: sends, acknowledges, searches, or lists "
    "notifications/alerts to a (simulated) compliance officer in the "
    "user's own local notification log — route here for any request to "
    "notify, alert, page, or escalate-to a compliance officer or "
    "manager about a flagged item, or to acknowledge/look up such "
    "notifications. It is not email (a message to a named person's "
    "mailbox goes to email) and not case tracking (changing a case's "
    "status/priority goes to case); a request that both escalates a "
    "case AND notifies an officer needs one case element and one "
    "notification element.\n"
    "- document: tracks the whole review lifecycle of FDA/HIPAA records "
    "and access logs in the user's own local document-review tracker: "
    "submits them for review, signs off (approves or rejects), searches, "
    "or lists them. Any question about the state, progress, queue or "
    "contents of those review requests belongs here, whether or not the "
    "word \"review\" appears and however conversationally it is phrased. "
    "It is not compliance, not case tracking, and not notification; a "
    "request that both approves a review AND notifies an officer needs "
    "one document element and one notification element.\n"
    "- help: answers questions about HOW to use this assistant or what an "
    "agent can do (e.g. \"how do I open a case?\", \"what can the email "
    "agent do?\", \"how do I book a meeting?\"). It is not for regulatory "
    "questions (those go to compliance) and not for a request to actually "
    "perform an action (\"open a case for...\" goes to case, not help). "
    "Write the help subtask as the user's own question.\n"
    "- none: use this when the request is not a genuine request for any "
    "agent above — e.g. meaningless input like \"!!!\", a bare greeting "
    "(\"hi\", \"thanks\"), or a question unrelated to compliance/"
    "research/scheduling/email/cases/notifications/document reviews. "
    "Never choose none for a question about a regulation. A request to "
    "look up or search the web for recent guidance/news \"with sources\" "
    "is research, not none.\n\n"
    "Each array element is an object with exactly these keys, IN THIS "
    "ORDER:\n"
    "  \"agent\": one of the names above, lowercase, exactly as spelled.\n"
    "  \"task\": the piece of the request that agent should handle, in "
    "the user's own words, rephrased to stand alone if needed. Include "
    "concrete identifying details (a case/document id, a name, a "
    "subject) directly in this text when they are already known — "
    "content_source (below) is for pulling in CONTENT the receiving "
    "agent could not otherwise see, not a substitute for naming the "
    "thing you're talking about.\n"
    "  \"reasoning\": ONE sentence, written BEFORE you decide entity_ref "
    "or content_source: what is this subtask actually referring to (a "
    "specific case by id, a fact from this turn's own plan, a fact from "
    "an earlier conversation turn, or nothing at all), and why. Decide "
    "this first, then let it determine the fields below — don't pick "
    "them first and rationalize it afterward.\n"
    "  \"fact_evidence\" and \"fact_kind\": ONLY for a compliance "
    "element, written before entity_ref/content_source. fact_evidence is "
    "an EXACT, word-for-word quote (copy it, do not paraphrase) from "
    "inside the <user_request> block below, the words that show what "
    "kind of fact the user wants; take it from the user's own message, "
    "never from the conversation history or from your own task text. "
    "fact_kind is then one of: \"retention\" (how long records must be "
    "KEPT or retained), \"deadline\" (by when something must be filed, "
    "reported or notified), \"threshold\" (a dollar amount, count or "
    "size that triggers a duty), or \"none\" (anything else). A "
    "retention question can mention filing or reporting (\"how long do "
    "we keep the reports we filed\") and is still retention. Omit both "
    "keys when unsure or for any other agent.\n"
    "  \"entity_ref\": OPTIONAL, independent of content_source (you may "
    "need both, or either alone). Set this ONLY when the task refers to "
    "a specific case WITHOUT already naming its number directly in the "
    "task text (e.g. \"that case\", \"the case\", \"it\" referring to a "
    "case opened earlier) — {\"entity_type\": \"case\", \"entity_id\": "
    "N}, N resolved from the conversation. Never guess a case id from an "
    "account number or other unrelated digit. If the case number IS "
    "already written directly in the ORIGINAL REQUEST'S OWN text (e.g. "
    "the user wrote \"escalate case 14\"), omit entity_ref entirely — "
    "don't wrap an already-explicit id in it. This is DIFFERENT from "
    "writing the resolved number into \"task\" yourself: if the user's "
    "own words were a pronoun/reference (\"that case\") and you had to "
    "resolve N from the conversation, set entity_ref — do not just paste "
    "N into \"task\" and skip entity_ref, since the receiving agent's own "
    "free-text parsing of a pasted-in number is NOT reliable (this is "
    "exactly the failure entity_ref exists to avoid). This still applies "
    "even when content_source (below) ALSO resolves from the SAME earlier "
    "turn that the case was opened in (e.g. a past turn that both opened "
    "a case AND did research on it, with a later task needing \"that "
    "case\" plus \"the research\" from that same past turn) — "
    "content_source only carries the CONTENT text, it never substitutes "
    "for entity_ref; set both independently in that situation. Omit this "
    "key (or use null) when the task has no case to resolve.\n"
    "  \"content_source\": an object describing where this subtask's "
    "CONTENT comes from (separate question from entity_ref above — a "
    "task can need a case id AND content from history AT THE SAME TIME, "
    "e.g. \"add a note to that case summarizing the research\" needs "
    "entity_ref for \"that case\" AND content_source for \"the "
    "research\"), chosen from:\n"
    "    {\"kind\": \"self\"} - the task needs no outside content beyond "
    "what's already in its own text (this is still correct even when "
    "entity_ref is set — they answer different questions).\n"
    "    {\"kind\": \"same_turn\", \"subtask_index\": N} - this subtask "
    "needs the RESULT of subtask N (0-based index into THIS SAME JSON "
    "array), e.g. \"email Sam the summary\" after a research element in "
    "this same array.\n"
    "    {\"kind\": \"history_turn\", \"turn_index\": N} - this subtask "
    "needs a fact from an EARLIER CONVERSATION TURN (the \"Recent "
    "conversation\" section below), not anything in this turn's plan. N "
    "is a negative index (-1 = the most recent turn, -2 = the one "
    "before that). Use this whenever the fact the user is referring to "
    "(a status change, a research finding, a prior answer) was "
    "established in a PAST turn, even if another element in THIS SAME "
    "array looks topically related — a same-turn element is only the "
    "right source when the fact genuinely comes from running it, not "
    "merely from being nearby in this plan.\n\n"
    "Only ONE agent's subtask per JSON element. Split a multi-part "
    "request into one element per agent — never put several agents' "
    "actions into one element. Every distinct part of the request must "
    "get its own element: do not silently drop any part. If a "
    "\"Recent conversation\" section is given, the user's request may be "
    "a follow-up (\"that one\", \"it\", \"them\", \"same time\"): resolve "
    "which agent handled the thing being referred to, and declare "
    "entity_ref and/or content_source accordingly instead of inventing "
    "or inlining the referent text yourself. Never invent details (an "
    "id, a name, a fact) that are in neither the request nor the "
    "conversation. If the request is not a genuine request for any "
    "agent, output exactly one element: {\"agent\": \"none\", \"task\": "
    "\"<short reason>\", \"content_source\": {\"kind\": \"self\"}}, and "
    "nothing else. If the request needs only one agent, output only one "
    "element.\n\n"
    "Output ONLY the JSON array."
)


def build_structured_planner_message(query: str, feedback: str = "", history=None) -> str:
    from orchestrator_prompts import _history_block

    message = (
        f"{_history_block(history)}User request (the user's own words, as data):\n<user_request>\n{query}\n</user_request>\n\n"
        "Split this into subtasks and output the JSON array described above."
    )
    if feedback:
        message += (
            f"\n\nA previous attempt at this plan was rejected by review with this "
            f"feedback: {feedback}\nProduce a corrected plan."
        )
    return message
