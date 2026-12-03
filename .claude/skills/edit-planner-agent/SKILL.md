---
name: edit-planner-agent
description: Use before changing src/planner_agent.py — the standalone top-level Planner agent (split out of orchestrator_agent.py's old planner_node/_parse_plan) that OrchestratorGraph delegates subtask-splitting to.
---

# edit-planner-agent

## What this is, and what it is NOT

`src/planner_agent.py`'s `PlannerGraph` is the top-level Planner half
of the Orchestrator/Planner pair described in `CLAUDE.md`'s "Target
end product" section — a **cross-agent**
component, distinct from each domain agent's own **internal**
Orchestrator/Planner node roles (`agents.py`'s
`classify_intent_node`/`planner_node`, `research_agent.py`'s
equivalents). It used to be an inline node
(`orchestrator_node.planner_node`/`_parse_plan`) inside
`orchestrator_agent.py`; it was extracted into its own module so the
Planner is "its own agent, like Orchestrator/Research" — a standalone
`AgentGraph` with the same `.handle(...) -> SimpleNamespace(answer=...,
trace=...)` shape every other agent in this repo exposes — rather than
code that only exists as a private function inside
`OrchestratorGraph`.

It is **not** a domain agent: it never answers a user's actual
question. Its `answer` is a human-readable rendering of the plan it
produced (`"agent: task"` lines, one per subtask); the structured plan
itself is what matters, exposed as `.handle(...).subtasks`
(`[{"agent": str, "task": str}, ...]`) for `OrchestratorGraph`'s
`dispatch` step to consume.

## Graph shape

```
plan -> END
```

Single node. `PlannerState` fields: `query`, `subtasks`, `answer`,
`trace`.

- **`plan_node`** is the only LLM call — it sends
  `orchestrator_prompts.PLANNER_SYSTEM_PROMPT` plus the raw query to
  `.chat()` and expects one `agent_name: subtask text` line **per
  agent the request actually needs, not one per available agent**
  (see `_parse_plan`) — confirmed with a real Groq call during manual
  testing of the Orchestrator page before the extraction: a purely
  compliance-shaped query produced a one-line plan. **Any line whose
  agent name isn't in `available_agents` is silently dropped** — this
  is what keeps a planner hallucinating an unknown agent name from
  ever reaching `dispatch_node`. If parsing produces zero valid
  subtasks (LLM unavailable, or every line failed to parse), it falls
  back to `DEFAULT_AGENT` (`"compliance"`) with the **full, unmodified
  query** — this project's population is assumed to mostly ask finance/
  compliance-shaped queries, so compliance is the safer default than
  dropping the request. Don't change `DEFAULT_AGENT` without
  understanding that reasoning first.
- **`available_agents`** is a fixed, injected set of agent names — not
  discovered dynamically. `OrchestratorGraph` constructs its
  `PlannerGraph` with `available_agents=list(self.agents.keys())` so
  the two stay in sync; running `PlannerGraph` standalone (the CLI demo,
  the Streamlit page) defaults to `DEFAULT_AVAILABLE_AGENTS =
  ("compliance", "research", "calendar")`, the same roster
  `OrchestratorGraph`'s own defaults use. Adding a future domain agent
  (Email is the one still outstanding — see `CLAUDE.md`'s "Target end
  product") means updating **both** `DEFAULT_AVAILABLE_AGENTS` here
  (for the standalone demo/page) and
  `orchestrator_prompts.PLANNER_SYSTEM_PROMPT`'s agent list (so the
  planner LLM is actually told about it) — `OrchestratorGraph` itself
  needs no change beyond adding the new agent to its own `agents`
  dict, since it always passes its own `agents.keys()` through. The
  Calendar agent was added exactly this way — see
  `edit-calendar-agent`'s "Cross-agent integration" section.

## Node function conventions — same as the other agents

Partial-update return (never mutate `state`), the node calls `_log`
(imported from `agent_common.py` as `_log`, same as `agents.py`/
`research_agent.py`/`orchestrator_agent.py`), the long-lived `llm` and
`available_agents` are keyword-only args wired via `lambda s:
plan_node(s, llm=self.llm, available_agents=self.available_agents)` in
`_build_graph`.

## `OrchestratorGraph`'s relationship to this module

`orchestrator_agent.py` no longer defines `planner_node`/`_parse_plan`/
`DEFAULT_AGENT` itself — it imports `PlannerGraph` from this module and
delegates to it via its own `planner_dispatch_node` wrapper, which
calls `planner.handle(state["query"])` and folds the returned
`subtasks`/`trace` into `OrchestratorState`. `OrchestratorGraph.__init__`
builds its default `self.planner = PlannerGraph(llm=self.llm,
available_agents=list(self.agents.keys()))` — **passing its own `llm`
down explicitly**, same reasoning as it already does for the default
`ComplianceAgentGraph`/`ResearchAgentGraph` instances (see
`edit-orchestrator-agent`): leaving `PlannerGraph` to resolve its own
`_default_llm()` would silently ignore whatever provider the
Orchestrator was actually built with (e.g. a UI toggle). An explicit
`planner=` override on `OrchestratorGraph.__init__` is accepted for
tests that need to stub planning directly, but existing orchestrator
tests don't need it — injecting `llm=`/`agents=` into `OrchestratorGraph`
is enough, since the default `PlannerGraph` it builds uses that same
`llm`.

## `_default_llm()`/`_log` are shared via `src/agent_common.py`

Same pattern as every other agent module — imported from
`agent_common.py` and re-exported as `_default_llm`/`_log` so this
module's own tests can `from planner_agent import _default_llm` the
same way the other agents' tests do.

## `src/orchestrator_prompts.py`

This module reuses `PLANNER_SYSTEM_PROMPT`/`build_planner_message`
unchanged — no new prompt file was needed for the extraction. Don't
duplicate these into `planner_agent.py`; `orchestrator_prompts.py`
still owns the prompt text (its `COMPOSER_SYSTEM_PROMPT`/
`build_composer_message` pair stays with `orchestrator_agent.py`/
`compose_node`, which this module has nothing to do with).

## Entry points

`planner_demo.py` (CLI, mirrors `demo.py`/`research_demo.py`/
`orchestrator_demo.py`) and `pages/3_Planner_Agent.py` (Streamlit page,
auto-discovered — no changes needed to `app_ui.py` or any other page).
Both construct a bare `PlannerGraph()`, which only ever makes the one
planning LLM call — no retrieval, no web search, no dispatch to a
domain agent, so this is the cheapest of the four entry points to run
for real.

## Test coverage

`tests/test_planner_agent.py` owns this module — `_parse_plan`'s
agent-name filtering/case-insensitivity/malformed-line handling, the
plan/fallback behavior (`PlannerGraph.handle` returning the right
`subtasks`/`answer` on success, and falling back to `DEFAULT_AGENT` on
LLM failure or an unparseable plan), and its own copy of the
`_default_llm`/`LLM_PROVIDER` coverage (same one-owning-file-per-module
reasoning as `test_research_agent.py`/`test_orchestrator_agent.py`).
Fakes the LLM only (same `.chat()`-capable fake shape as the other
agents' tests) — no domain agents involved at all, since this module
never dispatches to one.

`tests/test_orchestrator_agent.py` keeps its own integration tests
(single/multi-agent dispatch, composer fallback) unchanged — they
still work because `OrchestratorGraph`'s default `PlannerGraph` is
built from the same injected `llm=`. It additionally has
`test_default_planner_is_built_with_the_orchestrators_llm_and_agent_keys`,
the Planner-side counterpart to
`test_default_agents_are_built_with_the_orchestrators_llm`, asserting
`orch.planner.llm is fake_llm` and
`orch.planner.available_agents == {"compliance", "research"}` without
constructing a real `PlannerGraph`'s own `_default_llm()`.

## Roster display names

`planner_agent.AGENT_DISPLAY_NAMES` + `roster_phrase()` build the "Compliance, Research, ..., Notification, or Document" intro captions in `app_ui.py`, `pages/2_Orchestrator_Agent.py`, and `pages/3_Planner_Agent.py`. Adding an agent to `DEFAULT_AVAILABLE_AGENTS` requires a display-name entry (a test enforces it); the main page also has `_ROSTER_DESCRIPTIONS` in `app_ui.py`. Routing quality can be spot-checked live with `tests/test_live_planner.py` (`RUN_LIVE_PLANNER_TESTS=1`).

## Subtasks must be self-contained

`OrchestratorGraph` dispatches each subtask to its domain agent in isolation — the agent sees only that line, not the original query or the other subtasks. A later subtask that leans on an earlier one ("notify the compliance officer that it's done") leaves the agent without a subject, and e.g. the Notification agent sends nothing. The planner prompt therefore requires each subtask to restate the concrete details (document/case id, title, decision) it needs. `tests/test_live_planner.py::test_live_planner_later_subtasks_are_self_contained` checks this live (majority of 3) for "approve document 1 ..., and notify the compliance officer that it's done". The orchestrator passes subtask text through unchanged (existing dispatch tests assert it), the planner prompt asks for self-contained subtasks, but that was only ~40% effective on Groq, so `OrchestratorGraph.dispatch_node` also appends earlier subtasks as context to a vague later subtask (see `edit-orchestrator-agent`). The prompt also has a split rule + few-shot example for multi-agent requests; adding examples naming `research` made a plain HIPAA question route to research, so keep examples to agents you want to bias toward.

## Regulatory-concept guard (#43 follow-up)

`is_reg_concept_query(query)` = strong regulation term (`_REG_TERM`) + concept/comparison frame (`_REG_CONCEPT`: pillars/elements/components/requirements/vs/difference/compare...) + no web cue (`_WEB_CUE`). A research-only plan for such a query becomes one compliance subtask with the user's query (judged on the query, not the planner's task text, which often adds "research"). The Verifier reuses it for a deterministic accept. Measured on 12 new terse queries x 4 reps: compliance+accepted 29/48 -> 47/48 (the miss was a fused compliance+research plan for "aml program pillars", which the research-only guard does not touch); 0/40 on 10 negatives. Known gaps: "notify hhs of a breach?" (-> notification) and "ephi breach notifying individuals?" (-> case+notification) are left as is; no deterministic rule distinguishes them from "notify the compliance officer about case 5".
