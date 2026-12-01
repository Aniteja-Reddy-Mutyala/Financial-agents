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

## case_id check (warn, never block)

`submit_node` does a best-effort `CaseStore.get_case` lookup (same
`_case_warning` pattern as `edit-notification-agent`): a missing case adds
`case_warning` to the result, a note in the answer (inserted even if the
LLM omits it) and the template fallback, but the document is still
submitted. `DocumentAgentGraph` takes an optional `case_store`; with none
injected, the default `data/cases.json` is consulted only if it already
exists (never created). Store trouble means "no check". Tests monkeypatch
`DEFAULT_CASE_STORE_PATH` (autouse fixture) so none touch the real file.
