---
name: edit-notification-agent
description: Use before changing src/notification_agent.py, src/notification_store.py, or src/notification_prompts.py — the Notification/Escalation agent's LangGraph pipeline (nodes, edges, NotificationState, routing) and its local-simulation notification log, independent from edit-compliance-graph/edit-research-agent/edit-calendar-agent/edit-email-agent/edit-case-agent.
---

# edit-notification-agent

## A seventh, independent agent — not a node on another agent

`src/notification_agent.py`'s `NotificationAgentGraph` is a fully
separate `StateGraph`, state (`NotificationState`), and set of nodes —
same pattern as the Case agent (see `edit-case-agent`, which this was
modeled on). It shares only `agent_common.py`'s helpers (re-exported as
`_default_llm`/`_log`/`_get_langfuse_handler`/`_traced_invocation`) and
the generic `.chat()` method on `BedrockSummarizer`/`GroqSummarizer`.

## Scope

Local-simulation notification/escalation log (own JSON-file-backed
store, no real email/SMS/pager/Slack) that routes a flagged item to a
**simulated** compliance officer, with a send/acknowledge/search/list
capability. This was the "Notification/Escalation" candidate listed in
`CLAUDE.md`; its shape (intents, severity routing) was proposed to and
accepted by the user. Nothing is ever delivered to a real person, and a
notification's `case_id` is a plain reference. On `send`, a `case_id` is
checked against the Case store **before** anything is created: if the
store positively says "no case with id N", the send is **blocked** —
no notification is created, `result = {"send_blocked": ...}`, and
`synthesize_node` returns fixed wording ("I didn't send that
notification: ...") with **no LLM call**, so a model can never claim it
was sent (found via the Orchestrator e2e case "close case 9999 and
notify the CCO", which used to log a misleading "Case 9999 Closed"
notification). The check stays best-effort otherwise and never creates
`data/cases.json`: `NotificationAgentGraph(case_store=...)` injects a
store; otherwise the module-level `DEFAULT_CASE_STORE_PATH` is used only
if that file already exists; any case-store failure (OSError/bad JSON)
means "no check" and the notification is sent. Tests monkeypatch
`DEFAULT_CASE_STORE_PATH` (autouse fixture) so none touch the real
file. The Document agent now blocks the same way (see
`edit-document-agent`). The stores remain otherwise independent.

## `src/notification_store.py`

`NotificationStore` — `data/notifications.json` (gitignored mutable
state, auto-created empty). A notification: `id`, `subject`, `body`,
`severity` (`low|medium|high`), `recipient`, `case_id` (int or None),
`status` (`sent|acknowledged`), `created`, `acknowledged_at`.

- **Severity routing** lives in `SEVERITY_ROUTING` (low → Compliance
  Analyst, medium → Compliance Manager, high → Chief Compliance
  Officer). `create_notification` uses it only when no `recipient` is
  given; an explicit recipient must be one of `VALID_RECIPIENTS` (the
  routing table's values — fictional roles, not people).
- `normalize_recipient()` does a case-insensitive match against that
  directory; anything else → `None` (so the agent routes by severity
  rather than erroring, same "normalize, don't reject" rule as Case's
  domain/priority).
- `acknowledge_notification` is idempotent and keeps the first
  `acknowledged_at`. `search_notifications` with an empty query returns
  `[]` (deliberate, same as `CaseStore.search_cases`). Raises
  `NotificationStoreError` for malformed requests. Always pass a
  `tmp_path` path in tests.

## Graph shape

```
parse_request --[send]--------> send        --[ok]--> synthesize --> END
parse_request --[acknowledge]-> acknowledge --[ok]--> synthesize --> END
parse_request --[search]------> search      --[ok]--> synthesize --> END
parse_request --[list]--------> list        --[ok]--> synthesize --> END
parse_request --[parse failed / unknown intent]--> parse_error --> END
(any store node, on OSError/bad JSON) --[store error]--> store_error --> END
```

- **`parse_request_node`** classifies and extracts in one LLM call.
  Unactionable parses go to `parse_error`: `send` with no subject,
  `acknowledge` with no (int-coercible) notification id. Invalid
  severity/status/recipient and a non-int `case_id` are normalized to
  `None`, not errors. The parse prompt returns `""` severity when the
  request states none (it no longer defaults to `"medium"`); `send_node`
  then uses the named recipient's own level (`RECIPIENT_DEFAULT_SEVERITY`
  in `notification_store.py`, the inverse of `SEVERITY_ROUTING`: Analyst
  → low, Manager → medium, CCO → high), and `medium` only if neither a
  severity nor a recipient was given. An explicit severity is never
  changed.
  The parse prompt also offers a fifth intent, `none`, for gibberish/
  greetings/unrelated text; it is deliberately *not* in `VALID_INTENTS`,
  so it routes to `parse_error`. (Without it, Groq mis-parsed `"!!!"` as
  `list` and dumped the whole log.) The raw parse error goes to the
  trace only — never into the user-facing `parse_error` answer.
- **Severity is only trusted if the request states it.** `SEVERITY_CUES`
  (a word regex: urgent, critical, low/medium/high, routine, minor,
  priority, asap, heads-up, ...) must match the request text, otherwise
  the parsed severity is dropped (trace line `ignored unstated severity`)
  and the recipient's own level applies. Found on live Bedrock: Nova
  returned `"medium"` for "notify the CCO about the structuring pattern"
  despite the prompt saying to return `""`, which overrode the CCO's
  default of high (Groq obeyed the prompt). A prompt alone isn't enough
  across providers; if a legit severity phrase gets dropped, add its word
  to `SEVERITY_CUES`.
- **`acknowledge_node` is the one asymmetric node** (same as Case's
  `update_case_node`): an unknown id is a *normal outcome*
  (`{"rejected": msg}`, still goes through `synthesize`);
  only `OSError`/`JSONDecodeError` route to `store_error`.
- **`synthesize_node`**: second LLM call; `_template_draft` fallback
  branches on `sent_notification` / `acknowledged_notification` /
  `rejected` / `notifications`.

## Cross-agent integration

Registered under `"notification"` in `orchestrator_agent.py`'s default
`agents` dict, `planner_agent.py`'s `DEFAULT_AVAILABLE_AGENTS`, and
`orchestrator_prompts.py`'s `PLANNER_SYSTEM_PROMPT`. Keep those three in
sync. The prompt tells the planner how to split the three neighbors:
notify/alert/page an officer → `notification`; message to a named
person's mailbox → `email`; changing a case's status/priority → `case`;
"escalate case 1 and alert the CCO" → one `case` line plus one
`notification` line. **Planner routing between these has not been
measured against a real LLM** (see `edit-planner-agent` for how
non-deterministic routing is measured); run a few queries through
`planner_demo.py` before trusting it. Note the existing tests that
assert the default agent list (`test_planner_agent.py`,
`test_verifier_agent.py`, `test_orchestrator_agent.py`) must be updated
whenever an agent is added.

## Entry points and tests

`notification_demo.py` (CLI) and `pages/7_Notification_Agent.py`
(chat-style page, presentation-only history, no real memory; shows
unacknowledged notifications read-only below the chat). Tests:
`tests/test_notification_store.py` (store machinery) and
`tests/test_notification_agent.py` (plumbing with a fake `.chat()`
summarizer and a real `NotificationStore` on `tmp_path`, incl. its own
`_default_llm` and Langfuse coverage). No live-test file: its only live
boundary is the shared LLM call.

## Severity filter on list/search (#49)

`list_notifications`/`search_notifications` take `severity=` (validated against `VALID_SEVERITIES`). For list/search, `parse_request_node` decides the filter in code via `_derive_filter_severity`: exactly one literal low/medium/high in the request wins, else unambiguous urgent/routine wording (`_derive_severity`); a model-parsed severity the request text doesn't state is still dropped (`SEVERITY_CUES`). A `search` with no term but a severity ("search the low severity notifications") lists by that filter instead of returning nothing. The result and template/count scope carry `severity`. Status filtering (#39) already existed.
