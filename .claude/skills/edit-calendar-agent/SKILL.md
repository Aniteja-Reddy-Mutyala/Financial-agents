---
name: edit-calendar-agent
description: Use before changing src/calendar_agent.py, src/calendar_store.py, or src/calendar_prompts.py — the Calendar agent's LangGraph pipeline (nodes, edges, CalendarState, routing) and its local-simulation calendar store, independent from edit-compliance-graph/edit-research-agent.
---

## This is a fourth, independent agent — not a node on another agent

`src/calendar_agent.py`'s `CalendarAgentGraph` is a fully separate
`langgraph.graph.StateGraph`, state (`CalendarState`), and set of nodes
from `agents.py`/`research_agent.py` — deliberately, matching this
repo's existing multi-agent pattern. It shares with the other domain
agents: the `BedrockSummarizer`/`GroqSummarizer` classes (via their
generic `.chat()` method), and `src/agent_common.py`'s
`default_llm()`/`log_step()`/Langfuse helpers (re-exported here as
`_default_llm`/`_log`/`_get_langfuse_handler`/`_traced_invocation`, same
names every other agent module uses).

## Scope, confirmed before this was built

Local-simulation calendar (own JSON-file-backed store, no OAuth/real
calendar API) with a scheduling-assistant capability — matches
`CLAUDE.md`'s requirement to confirm scope before building Email/
Calendar, same way Research's scope was confirmed first. The reasoning
for local-over-real mirrors `edit-research-agent`'s `ddgs`-over-a-paid-
search-API precedent: free/no-auth, no new secret to manage for this
demo.

## `src/calendar_store.py` — the local-simulation calendar

`CalendarStore` is JSON-file-backed (`data/calendar_events.json`,
gitignored — mutable local state, not a checked-in seed/artifact —
auto-created empty on first use). Stdlib `json`/`datetime` only, no new
dependency. Times are `"HH:MM"` 24-hour strings, compared as minutes-
since-midnight ints internally; `find_conflict`'s overlap check is a
half-open interval (`start < other_end and other_start < end`), so two
events that exactly touch at a boundary (one ends 10:30, the next
starts 10:30) do **not** conflict — confirmed with a dedicated test
(`test_find_conflict_exact_boundary_touch_is_not_a_conflict`).
`create_event` does **not** itself check for conflicts — callers
(`book_event_node`) are expected to call `find_conflict` first; this is
a deliberate layering choice (store = dumb persistence + queries, agent
= the policy of "check before booking"), not a missing validation.
Always pass a `tmp_path`-based `path` in tests — never let a test touch
the real `data/calendar_events.json` (see `tests/test_calendar_store.py`).

## Graph shape

```
                              --[free, intent=schedule]-------> book_event ---[ok]---+
parse_request --[schedule/check_availability]--> check_availability                  >--> synthesize --> END
                              --[conflict]--------------------> propose_alternatives -+
                              --[free, intent=check_availability]-------------------->+
parse_request --[intent=list_events]--------------------------> list_events ---[ok]-->+
parse_request --[parse failed / unknown intent]-----------------> parse_error ------> END
(check_availability/book_event/list_events/propose_alternatives, on a
 corrupted/unreadable CalendarStore) --[store error]------------> store_error ------> END
```

`CalendarState` fields: `request`, `today` (injected — see below),
`parsed` (`{intent, date, start_time, duration_minutes, title,
attendees}`), `result` (shape varies by path — see `_template_draft`
in `calendar_agent.py` for every variant), `answer`, `trace`.

- **`parse_request_node`** is the only LLM call that both classifies
  intent and extracts structured fields in one shot (mirrors
  `research_agent.py`'s `extract_topics_node` combining what the
  compliance agent splits across two roles). On `ChatterUnavailable`,
  malformed JSON, or an intent/`date_phrase` that doesn't validate, it
  sets `parsed = {"intent": "unavailable", "error": ...}` and routes
  straight to `parse_error_node` — a static apology, no further LLM
  call, same "don't let a bad parse guess further downstream"
  principle as the compliance agent's verifier/escalate split.
- **`today` is injected**, not `date.today()` baked into the prompt
  builder — `CalendarAgentGraph.handle(request, today=None)` defaults
  it to the real date but tests pass a fixed string so date resolution
  is deterministic. **The LLM is asked to extract only the literal
  date phrase** (`"date_phrase"` in its JSON output — "today",
  "tomorrow", "next tuesday", ...), never to compute an actual date
  itself — `resolve_date_phrase(phrase, today)` does that in code
  immediately after parsing. This replaced an earlier version where
  the LLM resolved the date itself: confirmed via manual Groq smoke
  test that its date arithmetic was unreliable ("next Tuesday"
  resolved to an actual Saturday, repeatably, not a one-off). Don't
  revert to asking the model to compute the date — extend
  `resolve_date_phrase`'s vocabulary instead if a new phrase shape is
  needed (it currently handles today/tomorrow/yesterday, bare or
  next/this/coming-qualified weekday names, and an already-ISO date;
  anything else raises `ValueError`, routed the same as any other
  malformed parse). **A resolved date in the past is rejected, but only
  for `intent="schedule"`** — booking a meeting in the past is never
  useful, found as a real gap by manual testing (nothing stopped it
  before this check). `check_availability`/`list_events` for a past
  date stay allowed and unaffected ("was I free yesterday", "what was
  on my calendar last Monday" are legitimate) — don't widen this guard
  to those intents. `parse_error_node` gives this case its own wording
  ("I can't schedule a meeting in the past...") rather than the generic
  "couldn't understand" message, since the request WAS understood, it
  just named a date that's already gone. Note: only the *date* is
  checked, not time-of-day — "book a meeting today at 9am" when it's
  already 3pm still succeeds, since the agent has no notion of the
  current time, only the current date (`today`).
- **Parse-time validation (found by the e2e eval).** After parsing,
  `parse_request_node` (all in code, LLM output is untrusted):
  (a) `start_time`/`end_time` must be valid `HH:MM` else `""`;
  (b) a `check_availability` with no time whose request reads like
  "what's on / show / list" (and not free/available/open/busy) is
  corrected to `list_events`; (c) an explicit `end_time` not after
  `start_time` -> `parsed={"intent":"unavailable","kind":"invalid_range"}`,
  otherwise `end_time` sets `duration_minutes`; (d) `schedule` with no
  `start_time` -> `kind":"missing_time"` (previously fell through to
  `book_event_node` and raised `KeyError: 'start_time'`). Both kinds
  route to `parse_error_node`, which gives each its own message and
  books nothing; no synthesize call.
- **`check_availability_node`** (Verifier role, pure Python, no LLM):
  when `start_time` is given, computes `end_time` from
  `duration_minutes` and calls `CalendarStore.find_conflict`. When no
  specific time was given (a vague "am I free today" with no time),
  it calls `suggest_slots` instead and reports those as the day's free
  slots — this is a genuinely different shape of result from "checked
  one exact slot," not a conflict case, which is why `result` doesn't
  get a `start_time`/`end_time` key in that branch
  (see `test_check_availability_without_specific_time_lists_free_slots`).
- **`route_after_availability`**: conflict (for either `schedule` or
  `check_availability`) always goes to `propose_alternatives` — a user
  asking "am I free" when they're not still wants to see alternatives,
  not just a bare "no." Only `free` branches on intent: `schedule`
  books, `check_availability` never books even when free.
- **`book_event_node`**/**`list_events_node`**: thin pure-Python nodes,
  one `CalendarStore` call each.
- **Store failures now degrade the same way LLM failures do — a real
  gap found by manual retry/failure-mode testing.** Originally these
  four nodes (plus `propose_alternatives_node`) called `CalendarStore`
  with no try/except — a corrupted/unreadable `data/calendar_events.json`
  raised a raw `json.JSONDecodeError`/`OSError` out of `.handle()`.
  Fixed by catching a `StoreUnavailable = (OSError, json.JSONDecodeError,
  CalendarStoreError)` tuple in all four and routing to a new
  `store_error_node` (static apology, no further LLM call — same
  principle as `parse_error_node`); `route_after_availability` and the
  new `route_after_store_op` edges check `"error" in state["result"]`
  first. Covered by 5 tests in `test_calendar_agent.py` + 1 in
  `test_calendar_store.py` (corrupted-file contract). Template for any
  future agent's non-LLM failure modes (`CLAUDE.md`'s Conventions).
- **`synthesize_node`** (second, optional LLM call): builds the natural
  reply from whichever `result` shape is present; template fallback on
  `ChatterUnavailable` branches on which key is present (`booked_event`
  / `events` / `free` True-or-False) — see `_template_draft`, same
  "render the structured data directly" pattern as `research_agent.py`'s
  own `_template_draft`.

## Node function conventions — same as the other agents

Partial-update return (never mutate `state`), every node calls `_log`,
long-lived dependencies (`llm`, `calendar_store`) are keyword-only args
wired via `lambda s: node_fn(s, dep=self.x)` in `_build_graph`.
`CalendarAgentGraph(llm=None, calendar_store=None)` constructor
overrides for testability — tests always pass a `tmp_path`-based
`CalendarStore`, never the real default path.

## Nested-exception-tuple gotcha (a real bug caught while building this)

`parse_request_node` needs to catch both `ChatterUnavailable` (which is
itself a tuple, `(BedrockUnavailable, GroqUnavailable)`) and
`ValueError`/`json.JSONDecodeError` in one `except`. Writing
`except (ChatterUnavailable, ValueError, json.JSONDecodeError):` —
i.e. nesting the tuple inside the except tuple — raises `TypeError:
catching classes that do not inherit from BaseException is not
allowed` at runtime (confirmed on this project's Python version); it
is **not** silently flattened. The fix is to write out the flat tuple:
`except (BedrockUnavailable, GroqUnavailable, ValueError,
json.JSONDecodeError):`. If you ever need to combine `ChatterUnavailable`
with another exception type in a new `except`, flatten it explicitly —
don't assume Python flattens nested exception tuples.

## Cross-agent integration — wired into the top-level Orchestrator/Planner

This agent is
registered under the `"calendar"` key in `orchestrator_agent.py`'s
default `agents` dict, `planner_agent.py`'s `DEFAULT_AVAILABLE_AGENTS`,
and `orchestrator_prompts.py`'s `PLANNER_SYSTEM_PROMPT` agent list —
keep all three in sync if the agent's name or description ever changes
(see `edit-orchestrator-agent`/`edit-planner-agent` for why those three
places specifically). No changes were needed to `dispatch_node`/
`compose_node` themselves — adding this agent only meant registering
it, exactly as those skills already documented for "a future agent."

## `.chat()` — reused unchanged

`BedrockSummarizer`/`GroqSummarizer`'s generic `.chat(system_prompt,
user_message)` method (already added for the Research agent) is this
agent's only LLM entry point too — no new LLM method was needed.

## Entry points

`calendar_demo.py` (CLI, mirrors `research_demo.py`/`orchestrator_demo.py`)
and `pages/4_Calendar_Agent.py` (Streamlit page, auto-discovered — no
changes needed to `app_ui.py` or any other page). Both construct a
bare `CalendarAgentGraph()`.

**The Streamlit page is a chat interface mirroring `app_ui.py`'s main
page** (`st.session_state.calendar_history`, `st.chat_message` bubbles,
`st.chat_input`, example-request buttons, "Clear conversation") — a
real bug report in this project's history: it originally used a plain
`st.text_input` + button, and was found to feel inconsistent with the
main page's chat experience. This is a **UI-only** pattern — each turn
still calls `.handle()` independently with no context from earlier
turns; don't read the chat history back into the agent as real memory,
that's the separate, not-yet-started "Memory persistence" item in
`CLAUDE.md`'s "Target end product." It also renders today's stored
events read-only via a bare `CalendarStore()` call below the chat, so a
user can see the simulated calendar state without guessing.

## Test coverage

`tests/test_calendar_store.py` covers the store's machinery (clear-cut
+ edge cases — exact-boundary overlap, zero free slots, persistence
round-trip) against `tmp_path`, never the real data file.
`tests/test_calendar_agent.py` covers the graph's plumbing (all three
intents, free-vs-conflict branch, parse-failure and synthesize-failure
fallbacks, `resolve_date_phrase`'s own weekday/year-boundary/leap-year
arithmetic, the past-date-rejection guard for `schedule` vs. the
still-allowed past date for `check_availability`/`list_events`,
Langfuse wiring, own `_default_llm`/`LLM_PROVIDER` coverage row — same
one-owning-file-per-module reasoning as `test_research_agent.py`) using
a fake `.chat()`-capable summarizer and a real `CalendarStore` on a
`tmp_path` file (not faked — it's simple, local, stdlib-only, so
there's nothing a fake would meaningfully stand in for). No
live-network test file exists for this agent: its only live boundary
is the same Bedrock/Groq LLM call the other agents already make (no new
network dependency the way `ddgs` was for Research), so it doesn't need
its own `RUN_LIVE_*` gate — if one is
ever added, it should reuse `RUN_LIVE_BEDROCK_TESTS` for that reason,
not invent a third gate for the same boundary.

## Follow-ups and `context` (issue #30)

`CalendarAgentGraph.handle(request, today=None, context="")` takes the one
earlier chat turn as plain text (the Orchestrator passes it only to agents
that declare `context`). Two typed parse fields, both checked in code:
`earlier_date` (date words copied from the earlier turn) is used only when
those words are really in the context and the model's own `date_phrase` is
not in the request; `existing_event` (the request's words pointing at a
meeting already on the calendar, e.g. "the second meeting") turns a
no-time `check_availability` into `list_events` when it is a substring of
the request and the request has no free/available/busy wording. The
synthesis call also gets the user's request, so "who is the second meeting
with" is answered about that event. Without context the new fields change
nothing except that second rule.
