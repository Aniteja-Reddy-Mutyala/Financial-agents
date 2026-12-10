---
name: edit-email-agent
description: Use before changing src/email_agent.py, src/email_store.py, or src/email_prompts.py — the Email agent's LangGraph pipeline (nodes, edges, EmailState, routing) and its local-simulation mailbox, independent from edit-compliance-graph/edit-research-agent/edit-calendar-agent.
---

# edit-email-agent

## This is a fifth, independent agent — not a node on another agent

`src/email_agent.py`'s `EmailAgentGraph` is a fully separate
`langgraph.graph.StateGraph`, state (`EmailState`), and set of nodes
from `agents.py`/`research_agent.py`/`calendar_agent.py` —
deliberately, matching this repo's existing multi-agent pattern. It
shares with the other domain agents: the `BedrockSummarizer`/
`GroqSummarizer` classes (via their generic `.chat()` method), and
`src/agent_common.py`'s `default_llm()`/`log_step()`/Langfuse helpers
(re-exported here as `_default_llm`/`_log`/`_get_langfuse_handler`/
`_traced_invocation`, same names every other agent module uses).

## Scope, confirmed before this was built

Local-simulation mailbox (own JSON-file-backed store, no OAuth/real
email API) with a send/search/list capability — matches `CLAUDE.md`'s
requirement to confirm scope before building the Email agent, same way
Research's and Calendar's scope was confirmed first. The reasoning for
local-over-real mirrors `edit-calendar-agent`'s/`edit-research-agent`'s
free/no-auth-over-a-paid-or-OAuth-integration precedent — no new
secret to manage for this demo, and nothing is ever actually delivered.

## `src/email_store.py` — the local-simulation mailbox

`EmailStore` is JSON-file-backed (`data/emails.json`, gitignored —
mutable local state, not a checked-in seed/artifact — auto-created
empty on first use). Stdlib `json`/`datetime` only, no new dependency.
Emails live in one flat file tagged by `folder` ("inbox" or "sent"),
not two separate files — `list_emails`/`search_emails` filter by that
field. **`create_email("sent", ...)` is the only way an email is ever
added by this agent** — "send" never writes to "inbox", since there's
no real recipient to deliver to; an "inbox" entry only ever comes from
a test or the demo seeding one directly, standing in for "mail someone
else sent you". `search_emails` with an empty/whitespace-only `query`
returns `[]`, not "everything" — a deliberate choice, not a missing
validation (see its docstring). Always pass a `tmp_path`-based `path`
in tests — never let a test touch the real `data/emails.json` (see
`tests/test_email_store.py`).

## Graph shape

```
parse_request --[send]----> send   ---[ok]---> synthesize --> END
parse_request --[search]---> search ---[ok]---> synthesize --> END
parse_request --[list]-----> list   ---[ok]---> synthesize --> END
parse_request --[parse failed / unknown intent]--> parse_error ------> END
(send/search/list, on a corrupted/unreadable EmailStore) --[store error]--> store_error --> END
```

`EmailState` fields: `request`, `parsed` (`{intent, to, subject, body,
query, folder}`), `result` (shape varies by path — see
`_template_draft` in `email_agent.py` for every variant), `answer`,
`trace`.

- **`parse_request_node`** is the only LLM call that both classifies
  intent and extracts structured fields in one shot — same pattern as
  `calendar_agent.py`'s `parse_request_node`. Unlike the Calendar
  agent, there's no date resolution here (no `today` injection, no
  `resolve_date_phrase` equivalent) — email doesn't need it, keeping
  this agent simpler by design; don't add date parsing here unless a
  real request needs it. On `ChatterUnavailable`, malformed JSON, or an
  unknown/missing-recipient parse, it sets `parsed = {"intent":
  "unavailable", "error": ...}` and routes to `parse_error_node` — a
  static apology, no further LLM call. **A "send" with no recipient is
  treated as a parse failure**, not a different branch — there's
  nothing useful to do with a send request that names no "to".
- **`send_email_node`/`search_emails_node`/`list_emails_node`**: thin
  pure-Python nodes, one `EmailStore` call each — mirrors
  `calendar_agent.py`'s `book_event_node`/`list_events_node` shape.
- **Store failures degrade the same way LLM failures do**, from day
  one (unlike the Calendar agent, where this was a fix added after the
  fact — see `edit-calendar-agent`'s history). All three mailbox-
  touching nodes catch `StoreUnavailable = (OSError,
  json.JSONDecodeError, EmailStoreError)` and route to
  `store_error_node` (static apology, no further LLM call) via
  `route_after_store_op`, which checks `"error" in state["result"]`
  first — same template this repo now uses for every new agent's
  non-LLM failure modes (`CLAUDE.md`'s Conventions).
- **`synthesize_node`** (second, optional LLM call): builds the
  natural reply from whichever `result` shape is present; template
  fallback on `ChatterUnavailable` branches on which key is present
  (`sent_email` / `emails`) — see `_template_draft`, same "render the
  structured data directly" pattern as the other three agents' own
  `_template_draft`.

## Node function conventions — same as the other agents

Partial-update return (never mutate `state`), every node calls `_log`,
the long-lived `llm`/`email_store` dependencies are keyword-only args
wired via `lambda s: node_fn(s, dep=self.x)` in `_build_graph`.
`EmailAgentGraph(llm=None, email_store=None)` constructor overrides
for testability — tests always pass a `tmp_path`-based `EmailStore`,
never the real default path.

## Cross-agent integration — wired into the top-level Orchestrator/Planner

Registered under the `"email"` key in `orchestrator_agent.py`'s
default `agents` dict, `planner_agent.py`'s `DEFAULT_AVAILABLE_AGENTS`,
and `orchestrator_prompts.py`'s `PLANNER_SYSTEM_PROMPT` agent list —
keep all three in sync if the agent's name or description ever changes
(see `edit-orchestrator-agent`/`edit-planner-agent` for why those three
places specifically). No changes were needed to `dispatch_node`/
`compose_node` themselves. This completes the five-agent roster
`CLAUDE.md`'s "Target end product" describes — "Memory persistence" is
the one item still outstanding there.

## `.chat()` — reused unchanged

`BedrockSummarizer`/`GroqSummarizer`'s generic `.chat(system_prompt,
user_message)` method is this agent's only LLM entry point too — no
new LLM method was needed.

## Entry points

`email_demo.py` (CLI, mirrors `calendar_demo.py`/`research_demo.py`)
and `pages/5_Email_Agent.py` (Streamlit page, auto-discovered — no
changes needed to `app_ui.py` or any other page). Both construct a
bare `EmailAgentGraph()`.

**The Streamlit page is a chat interface mirroring
`pages/4_Calendar_Agent.py`'s** (`st.session_state.email_history`,
`st.chat_message` bubbles, `st.chat_input`, example-request buttons,
"Clear conversation") — same UI-only pattern: each turn still calls
`.handle()` independently with no context from earlier turns, don't
read the chat history back into the agent as real memory. It also
renders the inbox read-only via a bare `EmailStore()` call below the
chat, mirroring the Calendar page's "today's events" panel.

## Test coverage

`tests/test_email_store.py` covers the store's machinery (clear-cut +
edge cases — unknown folder, missing recipient, empty-query search
short-circuit, persistence round-trip) against `tmp_path`, never the
real data file. `tests/test_email_agent.py` covers the graph's
plumbing (all three intents, parse-failure and synthesize-failure
fallbacks, store-failure fallback for each of the three mailbox-
touching nodes, Langfuse wiring, own `_default_llm`/`LLM_PROVIDER`
coverage row — same one-owning-file-per-module reasoning as
`test_calendar_agent.py`) using a fake `.chat()`-capable summarizer and
a real `EmailStore` on a `tmp_path` file (not faked — simple, local,
stdlib-only, same reasoning as the Calendar agent's store tests). No
live-network test file exists for this agent: its only live boundary
is the same Bedrock/Groq LLM call the other agents already make, so it
doesn't need its own `RUN_LIVE_*` gate — reuse `RUN_LIVE_BEDROCK_TESTS`
if one is ever added, same reasoning as `edit-calendar-agent`.

## Follow-ups and `context` (issue #30)

`EmailAgentGraph.handle(request, context="")` takes the one earlier chat
turn (plus, for a later subtask, the user's own earlier parts of the same
message) as plain text; the Orchestrator passes it only to agents that
declare `context`. The parse may use it, but only through fields checked
in code: a send `to` must be words from the request or the earlier turn
(its name part counts); `party` likewise; `earlier_email` (the words that
point at an earlier email, e.g. "that last one") must be a substring of
the request, and then a `query` that only echoes it is cleared. A send
with no recipient now asks "Who should I send this to?" (kind
`missing_recipient`) instead of the generic rephrase message. A search that
names no folder and finds nothing in the default inbox is retried across
both folders (`folder_defaulted`); a party search for mail "to" someone
with the inbox named is widened to both (the inbox only holds mail to the
user). The store sorts same-second mail by id so "newest first" is true.
The synthesis prompt now also gets the user's request, so "what did the
last one say" is answered about the first (newest) email.
