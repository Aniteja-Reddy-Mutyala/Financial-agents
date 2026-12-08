# edit-verifier-agent

Use before changing `src/verifier_agent.py` or `src/verifier_prompts.py`
— the top-level Verifier agent that reviews a plan before
`OrchestratorGraph` dispatches it, and the retry-loop contract it has
with `orchestrator_agent.py`/`planner_agent.py`.

## What this is, and what it is NOT

`src/verifier_agent.py`'s `VerifierGraph` is the top-level Verifier
described in `CLAUDE.md`'s "Target end product" section (the resume
line's "Orchestrator, Verifier, Planner, ... agents") — a **cross-agent**
component, distinct from each domain agent's own **internal**
verifier_node role (`agents.py`'s/`research_agent.py`'s). It is **not**
a domain agent: it never answers the user's question, never dispatches
to anything, and has no knowledge of a domain agent beyond the plain
agent-name strings `OrchestratorGraph`/`PlannerGraph` already pass
around.

It judges one thing only: is `PlannerGraph`'s proposed plan (the
`subtasks` list) a sensible decomposition of the query, given the
agents actually available? It does not re-answer the query, does not
grade the eventual domain-agent answers, and does not duplicate
anything `compose_node` or a domain agent's own internal verifier does.

## Graph shape

```
verify -> END
```

Single node, mirroring `planner_agent.py`'s `PlannerGraph` shape
exactly. `VerifierState` fields: `query`, `subtasks`, `available_agents`,
`valid` (bool), `feedback` (str), `answer` (a human-readable rendering,
`"VALID"` or `"INVALID: <feedback>"`), `trace`.

- **`verify_node`** is the only LLM call — it sends
  `verifier_prompts.VERIFIER_SYSTEM_PROMPT` plus the query/plan/agent
  roster to `.chat()` and parses the reply with `_parse_verification`
  (tolerant, case-insensitive on VALID/INVALID, same parsing spirit as
  `planner_agent.py`'s `_parse_plan`). **Any reply that doesn't clearly
  say INVALID is treated as VALID** — an unparseable or malformed reply
  fails open, same as an LLM failure (see below); don't tighten this
  into a stricter parse that could reject a plan on a formatting
  fluke rather than a real planning problem.
- **On any LLM failure (`BedrockUnavailable`/`GroqUnavailable`),
  `verify_node` fails OPEN** — it treats the plan as valid with empty
  feedback, logs the outage, and never raises. This is the opposite
  direction from most of this repo's "never drop content" fallbacks
  (which substitute a template answer): here there is no content to
  preserve, and a Verifier outage must not block the whole Orchestrator
  pipeline from ever answering. Don't change this to fail closed
  (reject on LLM failure) without understanding that a Verifier outage
  would then force every query through `MAX_PLAN_RETRIES` retries for
  nothing.

## The retry-loop contract with `OrchestratorGraph`

`orchestrator_agent.py`'s graph shape is now
`plan -> verify -> (dispatch | retry -> plan | give_up -> dispatch) -> compose -> END`.
`route_after_verify` sends the graph back to `plan` with the verifier's
`feedback` threaded through `OrchestratorState["verifier_feedback"]`
(which `planner_dispatch_node` passes to `PlannerGraph.handle(query,
feedback=...)` — see `edit-planner-agent`'s note on the `feedback`
param) whenever `valid` is `False` and `retry_count <
MAX_PLAN_RETRIES` (currently `2`). Once retries are exhausted, `give_up`
logs that the orchestrator is proceeding with an unverified plan and
routes to `dispatch` anyway — **fail open at the orchestrator level
too**: a plan rejected on every attempt is still better than never
answering. Don't remove this cap or the system can loop indefinitely
on a persistently "wrong" verifier verdict.

`OrchestratorGraph.__init__` builds its default
`self.verifier = VerifierGraph(llm=self.llm, available_agents=
list(self.agents.keys()))` — same "pass `self.llm`/agent-keys down
explicitly" rule as the default `planner`/domain agents (see
`edit-orchestrator-agent`). An explicit `verifier=` override is
accepted for tests, same convention as `planner=`.

## `VerifierGraph.handle`'s return shape is wider than usual

Unlike every other agent in this repo, `.handle(query, subtasks) ->
SimpleNamespace(answer=..., trace=..., valid=..., feedback=...)` has
two extra fields beyond `answer`/`trace` — `OrchestratorGraph`'s retry
loop needs the structured verdict, not just a rendered string. This is
intentional; don't "clean it up" to match the narrower shape other
agents expose.

## `available_agents` default

Mirrors `planner_agent.PlannerGraph`'s default exactly — imports and
reuses `planner_agent.DEFAULT_AVAILABLE_AGENTS` rather than
redefining the agent roster a third time. Adding a future domain agent
still only requires updating `DEFAULT_AVAILABLE_AGENTS` in
`planner_agent.py` and `orchestrator_prompts.PLANNER_SYSTEM_PROMPT`'s
agent list (per `edit-planner-agent`) — `VerifierGraph` picks up the
same roster automatically when run standalone, and `OrchestratorGraph`
always passes its own `agents.keys()` through to both.

## `_default_llm()`/`_log` are shared via `src/agent_common.py`

Same pattern as every other agent module — imported and re-exported as
`_default_llm`/`_log`.

## `src/verifier_prompts.py`

One `VERIFIER_SYSTEM_PROMPT` constant + one `build_verifier_message(query,
subtasks, available_agents)` function, mirroring
`orchestrator_prompts.py`'s shape. Uses the same `.chat()` interface
both providers already expose — no provider-specific prompt drift risk
here either.

## Entry point

`verifier_demo.py` (CLI) — runs `PlannerGraph` first to get a plan
(since the Verifier has nothing to check without one), then
`VerifierGraph.handle(query, plan_result.subtasks)` and prints the
verdict. No Streamlit page — the Verifier is internal orchestrator
plumbing, not a user-facing isolation demo like Planner/Research/
Calendar/Email; add one later only if there's a real need to inspect
verifier behavior outside the Orchestrator flow.

## Test coverage

`tests/test_verifier_agent.py` owns `_parse_verification`'s parsing
(valid/invalid/malformed-reply variants) and `VerifierGraph.handle`'s
return shape (including the LLM-failure fail-open path), fakes the LLM
only — mirrors `test_planner_agent.py`'s pattern.

`tests/test_orchestrator_agent.py` owns the retry-loop integration
tests: verifier accepts first try (unchanged plumbing), verifier
rejects once then accepts on retry (asserting the retried planner
call's message contains the verifier's feedback), verifier rejects
every time (asserting fail-open after `MAX_PLAN_RETRIES` and a trace
line naming the retry count), and verifier LLM failure (fails open,
no retry triggered) — all with fake domain agents and a fake LLM whose
`.chat()` is scripted with a list of sequential replies (plan, verify,
plan, verify, ... in call order).

## Deterministic accepts (no LLM call)

`verify_node` accepts without calling the LLM: a none plan, a transaction report routed whole to compliance, a document status lookup routed to document, and (#43 follow-up) a single-compliance-subtask plan whose query `planner_agent.is_reg_concept_query` flags (strong regulation term + concept/comparison frame such as "pillars", "vs", "difference", "requirements", and no web cue). Measured before: "ctr vs sar difference" was rejected 3/3 by the LLM ("assign to research"). The LLM-failure path still fails open.

## None-plan-for-action guard (fail closed, capped)

`verify_node` rejects a `none` plan without an LLM call when `none_plan_action_cue(query)` finds a concrete write-agent imperative (named recipient/meeting/case/review) and no injection cue, info-question opening, negation, pasted headers, or >400 chars; a none plan whose task starts `declined:` (the Planner's own safety refusal) is always valid. Measured offline: 2/150 strictly-none routing items falsely rejected (both abusive/unsafe wording), 24/61 write-action lookalikes caught (partial recall by design). A persistent rejection is capped by `MAX_PLAN_RETRIES`, then `route_after_give_up` clarifies (a none plan has no agent to dispatch). Tests: `tests/test_verifier_none_guard.py`.
