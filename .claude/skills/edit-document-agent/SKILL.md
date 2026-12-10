---
name: edit-document-agent
description: Use before changing src/document_agent.py, src/document_store.py, or src/document_prompts.py — the Document Review agent's LangGraph pipeline (nodes, edges, DocumentState, routing) and its local-simulation FDA/HIPAA review sign-off tracker, independent from edit-compliance-graph/edit-research-agent/edit-calendar-agent/edit-email-agent/edit-case-agent/edit-notification-agent.
---

# edit-document-agent

## An eighth, independent agent — not a node on another agent

`src/document_agent.py`'s `DocumentAgentGraph` is a fully separate
`StateGraph`, state, and set of nodes — same pattern as the Case and
Notification agents (see `edit-case-agent`/`edit-notification-agent`,
which this was modeled on). It shares only `agent_common.py`'s helpers
(re-exported as `_default_llm`/`_log`/`_get_langfuse_handler`/
`_traced_invocation`) and the generic `.chat()` method on
`BedrockSummarizer`/`GroqSummarizer`.

## Scope

Local-simulation FDA (21 CFR Part 11) / HIPAA record and access-log
review sign-off tracker: its own JSON-file-backed store
(`src/document_store.py`, gitignored `data/documents.json`), no real
document-management or e-signature system. Capabilities: submit a
document for review, sign off (approve or reject), search, list. This
was the "Document Review" candidate in `CLAUDE.md`. Nothing leaves the
machine. Read `src/document_store.py` and `src/document_agent.py` for
the exact fields, statuses, intents, and graph shape — they are the
source of truth; this skill intentionally doesn't duplicate them.

Per the repo-wide convention, every node that touches the store must
catch `OSError`/bad-JSON and degrade to a store-error answer, and the
LLM calls fall back to a templated draft — `.handle()` never raises.

## Cross-agent integration

Registered under `"document"` in `orchestrator_agent.py`'s default
`agents` dict, `planner_agent.py`'s `DEFAULT_AVAILABLE_AGENTS` and
`AGENT_DISPLAY_NAMES`, `orchestrator_prompts.py`'s
`PLANNER_SYSTEM_PROMPT` (including its `none` bullet's list of
domains), and `app_ui.py`'s `_ROSTER_DESCRIPTIONS`. Keep those in sync.
The prompt separates `document` from its neighbors: submit/approve/
reject/sign-off a record or access-log review → `document`; regulatory
Q&A → `compliance`; opening/escalating an investigation ticket →
`case`; alerting an officer → `notification`; "approve review 2 and
notify the CCO" → one `document` line plus one `notification` line.
Planner routing for it is covered by mocked tests plus the gated
`tests/test_live_planner.py` cases (`RUN_LIVE_PLANNER_TESTS=1`), which
have not necessarily been run against a real LLM — run them before
trusting the routing. Existing tests asserting the default agent list
(`test_planner_agent.py`, `test_verifier_agent.py`,
`test_orchestrator_agent.py`) must be updated whenever an agent is added.

## Entry points and tests

`document_demo.py` (CLI) and `pages/8_Document_Agent.py` (chat-style
page, presentation-only history, no real memory; shows pending reviews
read-only below the chat). Tests: `tests/test_document_store.py` and
`tests/test_document_agent.py` (fake `.chat()` summarizer, real store on
`tmp_path`, own `_default_llm`/Langfuse coverage). No live-test file: its
only live boundary is the shared LLM call.

## Missing title (found by the e2e eval)

The parse prompt no longer lets the LLM invent a title, and
`parse_request_node` also rejects placeholder titles
(`_is_placeholder_title`: empty, or only words like "document"/"review"/
"record"/"for") so "submit a document for review" creates no record.
`parse_error_node` answers "I need a title" for that case (matched on
the "had no title" error text) instead of the generic rephrase message.

## case_id check (positively-missing case blocks the submit)

Same behavior as `edit-notification-agent`. `submit_node` does a best-effort
`CaseStore.get_case` lookup (`_case_warning`) **before** creating anything:
if the Case store positively says "no case with id N", the submit is
**blocked** - no record is created, `result = {"submit_blocked": ...}`, and
`synthesize_node` returns fixed wording ("I didn't submit that document for
review: ...") with **no LLM call**, so a model can't claim it was submitted.
A missing/unreadable Case store (OSError/bad JSON) means "no check" and the
document is submitted; no `case_id` means no lookup. `DocumentAgentGraph`
takes an optional `case_store`; with none injected, the default
`data/cases.json` is consulted only if it already exists (never created).
Tests monkeypatch `DEFAULT_CASE_STORE_PATH` (autouse fixture).

## Sign-off needs an explicit decision cue (#54)

**Schema field replaces the clause regex (#45).** The parse JSON starts with `decision_evidence` (a verbatim quote of the user's order) then `decision_requested` (`approve`/`reject`/`none`); the request sits in a `<request>` block, plus a `<user_message>` block when the Orchestrator rewrote it. `_validated_decision` accepts a sign_off only if the evidence is a substring of the user's own words (`original_query` when present), contains a decision word, and the text before it back to the last `, ; . ? !` is not question-shaped; a missing/malformed field means read-only search. The write uses `decision_requested`, not the loose `decision` field. The old `_CLAUSE_SPLIT`/`_has_decision` is gone. Test fakes write `"@auto"` evidence that `tests/test_document_agent.py::_fill` replaces with a quote from the parse message.

`parse_request_node` executes a `sign_off` only if the request text itself (first line, minus Orchestrator-appended context) has an explicit decision cue (`approve`/`reject`/`sign ... off`/`mark ... approved`/`as approved`) and is not question-shaped (leading is/has/was..., trailing `?`, `status of`, `should I`) unless it is a polite imperative ("can you approve ..."). Otherwise a status-cue request degrades to a read-only search (logged in the trace) and anything else gets the rephrase answer. Guards on the text the agent sees, which may be the planner rewrite.

**Follow-up: the user's own words too.** With history, a referential follow-up ("is that one done") is dispatched as the planner's resolved task, which the planner sometimes rewrites into an imperative ("approve document review 1"; 1 of 16 live runs after the first fix, 3 of 16 before). `OrchestratorGraph.dispatch_node` therefore passes `original_query=state["query"]` to any agent whose `.handle` explicitly declares that keyword (`_accepts_kwarg`; plain `.handle(query)` agents are untouched). `_explicit_sign_off(request, original_query)` requires BOTH to carry an explicit, non-question decision cue; otherwise the sign_off degrades to a read-only search.
**Id-less sign-off.** An explicit sign-off with no standalone number ("please sign off the Q3 log as approved") is resolved in `sign_off_node` only when exactly one document is pending, it shares a word with the request, and every digit-bearing word ("q3") appears in its title; otherwise nothing is written and the answer asks for the review id.

## Referential status questions (#52)

A status question that only points at a document ("Is it approved yet?", "whats the status of that one?") is detected in code (`_is_bare_referential_question`: question-shaped, has a referent, no id/identifier/other content words) and parsed as a read-only search with `referential=True`, whatever the model said (sign_off/none/list/search) and even if the parse LLM is down. `search_node` resolves it with `_resolve_referent`: the document whose title best overlaps the Orchestrator's `("it" refers to ...)` context, else the most recent pending one, else the most recent. Separately, a status-question search that comes back empty under a status filter it was asking about ("is the Q3 log approved?" parsed with status=approved) retries without that filter. A named-but-missing document is never resolved to another one, and #54 still holds: nothing here writes.
