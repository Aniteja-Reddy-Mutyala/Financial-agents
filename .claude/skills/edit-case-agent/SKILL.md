---
name: edit-case-agent
description: Use before changing src/case_agent.py, src/case_store.py, or src/case_prompts.py — the Case/Ticket agent's LangGraph pipeline (nodes, edges, CaseState, routing) and its local-simulation case tracker, independent from edit-compliance-graph/edit-research-agent/edit-calendar-agent/edit-email-agent.
---

# edit-case-agent

## A sixth, independent agent — not a node on another agent

`src/case_agent.py`'s `CaseAgentGraph` is a fully separate
`StateGraph`, state (`CaseState`), and set of nodes — same pattern as
the Email agent (see `edit-email-agent`, which this was modeled on).
It shares only `agent_common.py`'s helpers (re-exported as
`_default_llm`/`_log`/`_get_langfuse_handler`/`_traced_invocation`) and
the generic `.chat()` method on `BedrockSummarizer`/`GroqSummarizer`.

## Scope, confirmed before this was built

Local-simulation case/ticket tracker (own JSON-file-backed store, no
real case-management system) for BSA/AML SAR-style compliance case
tracking, with an open/update/search/list capability. Confirmed with
the user, same as Research/Calendar/Email. Nothing is ever filed with
a regulator or routed to a real person (escalation is only a status
value — a real Notification/Escalation agent is a separate candidate
in `CLAUDE.md`).

## `src/case_store.py`

`CaseStore` — `data/cases.json` (gitignored mutable state, auto-created
empty). A case: `id`, `title`, `domain` (`bsa_aml|fda|hipaa|sox|other`),
`priority` (`low|medium|high`), `status` (`open|in_review|escalated|
closed`), `description`, `notes` (list of `{timestamp, text}`),
`created`, `updated`. `update_case` validates *before* writing, so a
rejected update never half-applies; it requires at least one of
status/priority/note. `search_cases` matches title, description and
notes, and an empty query returns `[]` (deliberate, same as
`EmailStore.search_emails`). Raises `CaseStoreError` for malformed
requests (unknown id/status/priority/domain, empty title). Always pass
a `tmp_path` path in tests.

## Graph shape

```
parse_request --[open]----> open   --[ok]--> synthesize --> END
parse_request --[update]--> update --[ok]--> synthesize --> END
parse_request --[search]--> search --[ok]--> synthesize --> END
parse_request --[list]----> list   --[ok]--> synthesize --> END
parse_request --[parse failed / unknown intent]--> parse_error --> END
(any case node, on OSError/bad JSON) --[store error]--> store_error --> END
```

- **`parse_request_node`** classifies and extracts in one LLM call.
  Unactionable parses go to `parse_error`: `open` with no title,
  `update` with no (int-coercible) case id, `update` that changes
  nothing valid. Invalid enum values (status/priority/domain) are
  normalized, not errors: domain -> `other`, status/priority -> `None`
  ("not specified"); `open` then defaults priority to `medium` in
  `open_case_node`. An invalid status alone on an `update` therefore
  counts as "changed nothing" (tested).
- **`update_case_node` is the one asymmetric node**: an unknown case id
  is a *normal outcome*, not an outage. It catches `CaseStoreError`
  separately and returns `{"rejected": msg}`, which still goes through
  `synthesize` so the user hears which id was wrong; only
  `OSError`/`JSONDecodeError` produce `{"error": ...}` and route to
  `store_error`. The other three nodes treat any `StoreUnavailable`
  (incl. `CaseStoreError`) as `store_error`, since normalization means
  it can't happen for a well-formed parse.
- **`synthesize_node`**: second LLM call; `_template_draft` fallback
  branches on `opened_case` / `updated_case` / `rejected` / `cases`.

## Cross-agent integration

Registered under `"case"` in `orchestrator_agent.py`'s default `agents`
dict, `planner_agent.py`'s `DEFAULT_AVAILABLE_AGENTS`, and
`orchestrator_prompts.py`'s `PLANNER_SYSTEM_PROMPT`. Keep those three in
sync if the name/description changes. The prompt line deliberately
tells the planner that *regulatory questions* go to `compliance` and
only *case tracking* goes to `case` — **planner routing between these
two has not been measured against a real LLM** (see
`edit-planner-agent` for how non-deterministic routing is measured);
run a few "open a case…" / "what does 31 CFR 1020 say…" queries
through `planner_demo.py` before trusting it.

## Entry points and tests

`case_demo.py` (CLI) and `pages/6_Case_Agent.py` (chat-style page,
presentation-only history, no real memory; shows open cases read-only
below the chat). Tests: `tests/test_case_store.py` (store machinery) and
`tests/test_case_agent.py` (plumbing with a fake `.chat()` summarizer
and a real `CaseStore` on `tmp_path`, incl. its own `_default_llm` and
Langfuse coverage). No live-test file: its only live boundary is the
shared LLM call.
