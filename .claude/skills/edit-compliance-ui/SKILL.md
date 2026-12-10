---
name: edit-compliance-ui
description: Use before changing app_ui.py, the Streamlit web UI's main chat page — layout, the provider selector (Groq/Bedrock/Anthropic), chat history, or anything rendered in the browser. Covers the caching pattern, how the toggle picks the LLM provider, how the Orchestrator-backed main page differs from the per-agent pages under pages/, and how to manually test it since it has no automated test coverage.
---

## It's the Orchestrator-backed main page — not the Compliance agent directly

`app_ui.py` is a thin Streamlit front-end over `OrchestratorGraph` from
`src/orchestrator_agent.py`, **not** `ComplianceAgentGraph` directly.
One chat box routes each question to any combination of the
Compliance, Research, and Calendar agents (via the top-level Planner),
and composes one answer — this is the default web UI experience for
the whole repo, not a single-domain page. See `CLAUDE.md`'s "Target end product" and
`edit-orchestrator-agent`/`edit-planner-agent` before assuming this
page only talks to Compliance.

Because the result shape is `OrchestratorGraph.handle(...)`'s
`SimpleNamespace(answer=..., subtasks=..., subtask_results=..., trace=...)`,
not `ComplianceAgentGraph`'s own `(intent=..., verification=..., answer=...,
trace=...)` — there is no single `intent`/`grounded` badge to render
here any more (a plan can span zero, one, or two domain agents, each
with its own notion of "grounded"). `_routed_badge()` shows which
agent(s) the plan actually dispatched to instead, derived from
`result.subtasks`.

## Every other agent has its own page — don't fold them in here

`pages/1_Research_Agent.py`, `pages/2_Orchestrator_Agent.py`,
`pages/3_Planner_Agent.py`, and `pages/4_Calendar_Agent.py` are each a
standalone agent's own Streamlit page, auto-discovered by Streamlit's
multipage convention (any `.py` under `pages/` next to `app_ui.py`) —
none of them required changes to this file, and that should stay true.
These pages exist specifically so each agent can still be exercised
**in isolation** for testing, even though the main page now also runs
the Orchestrator end to end — don't consolidate them into `app_ui.py`
or remove them because they look redundant with the main page. If
you're tempted to add agent-specific
UI logic into `app_ui.py` "since it's already open," don't — see the
matching `edit-*-agent` skill instead, and `CLAUDE.md`'s "Target end
product" for why this repo keeps each agent's UI as its own page.

## It's presentation only — no business logic here

If you find yourself writing planning logic, dispatch logic, intent
logic, retrieval logic, or prompt text inside `app_ui.py`, that belongs
in `src/` instead — load `edit-orchestrator-agent`, `edit-planner-agent`,
`edit-compliance-graph`, or `bedrock-llm-integration` depending on which
piece it actually is, put it there, then just call it from the UI.

## Caching — don't rebuild the agent per interaction

`_load_agent(mode)` is wrapped in `@st.cache_resource`, keyed on the
provider `mode` string (`groq`/`bedrock`/`anthropic`, built by
`src/ui_providers.build_orchestrator`). This matters because `OrchestratorGraph()`
builds a real `ComplianceAgentGraph` (which re-trains the intent
classifier and reloads the embedding index from disk), a real
`ResearchAgentGraph`, and a real `CalendarAgentGraph` internally —
without caching, every single chat
message would silently redo all of that. If you add a new toggle/
setting that changes how the agent is built, either fold it into
`_load_agent`'s cache key or the app will rebuild needlessly; don't
just build a new agent inline in the response-handling code.

## The toggle picks an LLM provider throughout the whole flow — it is NOT an offline/free mode

Since the Anthropic option landed, the sidebar is a single radio
(`ui_providers.MODE_LABELS`): Groq (default), Bedrock, or "Anthropic Haiku
(all agents)". The Anthropic mode builds the
Orchestrator exactly like `LLM_PROVIDER=anthropic` (env set only during
construction, so `default_subagent_llm`/`default_planner_llm` apply the
mapping, now all agents on Haiku unless `SUBAGENT_PROVIDER` is set; don't duplicate it in the UI) and falls back to Groq with a warning
when `ANTHROPIC_API_KEY` or the `anthropic` package is missing. The older
text below describes the Bedrock/Groq pair: it builds either `None` (→
`OrchestratorGraph`'s own `_default_llm()`, Bedrock) or a
`GroqSummarizer()` and passes it as `OrchestratorGraph(llm=...)` — see
`_load_agent` in `app_ui.py`. `OrchestratorGraph.__init__` passes that
same `llm` down to the `ComplianceAgentGraph`/`ResearchAgentGraph`/
`CalendarAgentGraph`/`PlannerGraph` instances it builds by default (see
`edit-orchestrator-agent`'s llm-passthrough note), so this one toggle
controls planning, composing, and every domain agent's own answers —
not just one summarization step, unlike this page's old
Compliance-only design. This is the same interchangeable-provider
design as `LLM_PROVIDER` elsewhere in the project
(`bedrock-llm-integration` skill) — the UI just exposes it as a
toggle instead of an env var. `GroqSummarizer` needs `GROQ_API_KEY` in
the environment (nothing auto-loads `.env` — source it before
`streamlit run`, see `run-evaluation-suite`'s `.env` conventions); if
it's missing, or any Groq call fails for any other reason, each step
falls back to its own already-tested fallback (templated draft for
Compliance, concatenated per-agent answers for the Orchestrator's
composer, routing the full query to `compliance` for the Planner) —
never a crash.

**This toggle does NOT make the whole app free, in either position.**
Retrieval (`Retriever`, backed by Bedrock Titan embeddings — see
`bedrock-rag-retrieval`) has no offline/mocked path in the UI: whenever
the plan dispatches to Compliance, that call makes one real, billed
Bedrock embedding call regardless of the toggle, and the toggle's off
position makes real Groq calls instead of free ones for planning/
composing/answering. Don't describe either position as "offline" or
"free" anywhere in the UI text or docs without that caveat.

## Citation de-duplication

`summarizer_node`/`escalate_node` (in `src/agents.py`) append a trailing
`"\n\nCitations: ..."` line to `answer` — useful for `demo.py`'s plain-text
CLI output. When a plan dispatches to Compliance alone,
`compose_node` forwards that answer verbatim, so this trailing line can
still reach `app_ui.py`'s `result.answer` unchanged; `_answer_body()`
strips it before `st.write()`-ing the answer so it isn't shown twice
(once inline, once as the styled citations caption). A composed
multi-agent answer generally won't have this exact trailing line, so
the strip is a no-op there — don't assume it's dead code just because
most example queries exercise more than one agent. If you change the
CLI's citation-line format in `agents.py`, update `_answer_body()`'s
split string to match, or the duplicate will come back.

## Known limitation this UI will visibly surface

The plan step's agent choice isn't verified against the query — a
wrong plan dispatches to the wrong agent(s) downstream, the same
structural risk as the Compliance agent's own intent classifier having
a "stylistically plausible but genuinely uncovered topic" blind spot
(documented in `edit-compliance-graph`'s "known rough edge" and
README's "Honest limitations"). That's existing backend behavior being
shown faithfully through the routed-agent badge, not a UI bug — don't
try to patch it from the UI side; if it's ever fixed, it belongs in
`planner_agent.py`/`verifier_node`/`retriever.py`, not here.

## Testing a change — manual only, no pytest coverage

This file has no automated tests (Streamlit UI rendering isn't practically
unit-tested in this project — that's a deliberate, documented gap, not an
oversight; see README's "Honest limitations"). To verify a change:

1. `python3 -m pip install -r requirements.txt` (installs `streamlit`).
2. `streamlit run app_ui.py` (or via the Claude Code browser pane's
   `preview_start` with a `.claude/launch.json` entry — see the
   `compliance-ui` config already set up for this project, and the
   `run-ui` skill).
3. Every question that the plan dispatches to Compliance costs at
   least one real, billed Bedrock embedding call regardless of the
   toggle (see above), plus one more real/Groq call per agent the plan
   actually dispatches to, plus up to 2 more for the Orchestrator's own
   plan/compose steps — there is no zero-cost path through this page.
   Don't loop through all 5 example questions in both toggle positions
   "to be thorough" (see cost-awareness rules in
   `bedrock-llm-integration` and `bedrock-rag-retrieval`); one or two
   real questions per toggle position is enough to confirm a change
   works — prefer one single-domain example and one multi-domain
   example so both the forwarded-answer path and the composed-answer
   path both get exercised.
4. Click at least one example button, submit at least one free-typed
   question via the chat input, expand "Show reasoning trace" once, and
   reload the page to confirm it still renders from a clean session.
5. If you changed anything citation- or answer-formatting related,
   specifically check there's no duplicate citations line (see above).
6. If you touched the routed-agent badge, confirm it's absent/empty
   only when `result.subtasks` is empty (shouldn't normally happen —
   `PlannerGraph` always falls back to at least `DEFAULT_AGENT`), and
   lists every distinct agent the plan actually used, not just the
   first one.
