# CLAUDE.md

Guidance for Claude Code (or any agent) working in this repository.

## Session management (Claude Code)

`session-handoff` (`.claude/skills/session-handoff/SKILL.md`) compacts the
current conversation into a handoff brief and starts a fresh session
pre-loaded with it (`mcp__ccd_session__start_session`) — based on Matt
Pocock's `handoff` skill (https://github.com/mattpocock/skills, MIT
licensed) for the brief-compiling instructions, with a different
delivery mechanism (see the skill's own Attribution section for why: an
earlier same-session clear+hook-reinject approach didn't work in this
environment and was dropped). It's meant to fire proactively on phrasing
like "wrap up" or "let's end here", not just on an explicit
`/session-handoff` invocation.

Nothing here commits or tracks the handoff brief itself — it only lives
in the new session's starting prompt (plus an optional OS-temp-directory
copy, per the skill's "Optional" section).

## What this project is

A small, locally-runnable recreation of a multi-domain compliance agent
(BSA/AML, FDA e-records, HIPAA, SOX), built to mirror (at demo scale) the
Gen AI Engineer work described for the Northern Trust project: LangGraph
multi-agent orchestration, a dense-embedding RAG pipeline over regulatory
text (always Amazon Bedrock Titan embeddings, not TF-IDF — Groq has no
embeddings API), intent classification, and an LLM call for the final
answer — **model-agnostic between Amazon Bedrock and Groq** (an
open-weight model), selected via `LLM_PROVIDER`. See
[README.md](README.md) for the full architecture and how each piece maps
back to the original project.

**This is a multi-agent repo**: alongside the compliance agent above,
`src/research_agent.py` (`ResearchAgentGraph`) is a second, fully
independent LangGraph agent — given a document (e.g. a resume PDF) and/or
a topic, it extracts up to 3 concrete things worth researching, searches
the open web for each (via `ddgs`, free, no API key), and synthesizes a
report with sources. It shares the `BedrockSummarizer`/`GroqSummarizer`
classes (via their generic `.chat()` method) and the `LLM_PROVIDER`
pattern with the compliance agent, but has its own state, nodes, prompts,
and tests — it is **not** a node bolted onto `ComplianceAgentGraph`. This
is meant to be the first of several independent *domain* agents sharing
this codebase; see `edit-research-agent` before adding the next one
(Email/Calendar, per "Target end product" below).

`src/orchestrator_agent.py` (`OrchestratorGraph`) is a third module, but
a *different kind* of agent from the two above — it's the cross-agent
Orchestrator/Planner layer that sits in front of Compliance/Research
(and any future domain agent), not another domain agent itself. See
"Target end product"'s "Cross-agent integration" bullet and
`edit-orchestrator-agent` before touching it.

`src/planner_agent.py` (`PlannerGraph`) is a fourth module: the
top-level Planner itself, pulled out of what used to be
`orchestrator_agent.py`'s own inline `planner_node`/`_parse_plan` so
the Planner is its own standalone agent — same `.handle(...) ->
SimpleNamespace(answer=..., trace=...)` shape as every other agent
here — rather than private code living only inside
`OrchestratorGraph`. `OrchestratorGraph` now delegates to it
(`self.planner = PlannerGraph(llm=self.llm,
available_agents=list(self.agents.keys()))`) instead of defining the
planning logic itself. See `edit-planner-agent` before touching it.

## Target end product

The user's goal for this repo is to grow it into a small multi-agent
*ecosystem* matching one specific sentence from the real Northern Trust
resume this project recreates: *"Designed autonomous LLM agent
ecosystems (Orchestrator, Verifier, Planner, Email, Calendar, Compliance
agents) with memory persistence and role-based specialization."*
Mapping that onto what exists/is planned here:

- **Orchestrator / Verifier / Planner** — these names now map onto two
  *different* levels, both intentional (see the Cross-agent integration
  bullet below for the top-level pair's full flow):
  - **Per-agent internal roles** — node roles *inside* each domain agent
    (see `classify_intent_node`/`verifier_node`/`planner_node` in
    `agents.py`, and the equivalent intake/extract/research nodes in
    `research_agent.py`). Each new agent gets its own version of this
    internal role-based specialization, not a shared instance across
    agents. Unchanged by the point below.
  - **Top-level Orchestrator and Planner** — a *separate*, cross-agent
    pair that sits in front of all the domain agents (Compliance,
    Research, Calendar, …): the Orchestrator receives the user's query
    and the final composed answer; the Planner sits between the
    Orchestrator and the domain agents, turning one query into a plan
    and subtasks assigned to whichever agent(s) can handle them. See
    Cross-agent integration below for the full request/response flow.
    Planned, not built — same as every other item in this list.
- **Compliance agent** — done (`src/agents.py`).
- **Research agent** — done (`src/research_agent.py`).
- **Email agent, Calendar agent** — planned, not built yet. Don't start
  these without first confirming scope with the user (what they should
  actually do, real-service vs. local-simulation, per the same kind of
  design pass `edit-research-agent`/this file's history show for the
  Research agent) — this file records the *target*, not a green light to
  build them unprompted. (Calendar agent's scope has since been
  confirmed — see the entry just below this list once it exists —
  local-simulation calendar store, scheduling-assistant capability.)
- **Memory persistence** — not implemented yet for any agent. Today,
  each `.handle(...)` call is a single, stateless graph invocation; nothing
  survives between calls except what the UI's own `st.session_state`
  chat history re-sends as part of a fresh call. Real persistence (the
  resume's phrase) means wiring a LangGraph checkpointer (e.g.
  `MemorySaver` for in-process, or a `Sqlite`/`Postgres` saver for actual
  cross-run persistence) so an agent's own graph state — not just a UI's
  chat log — survives across turns of a conversation. Planned, not done;
  don't add this silently as a side effect of an unrelated change.
- **Cross-agent integration** — the top-level Orchestrator/Planner
  piece itself is **done** (see the "Done" paragraph below); Calendar/
  Email are the still-planned domain agents it would route to once
  built. Before this existed, Compliance and Research were fully
  independent graphs with no shared routing between them — a user's
  query only ever reached one agent, whichever page/CLI entry point
  they used. The end goal (now built for Compliance/Research, same
  shape for any future agent) is a **top-level Orchestrator → Planner →
  domain agents → Orchestrator** flow, one call per incoming user
  query:

  1. The user's query goes to the **top-level Orchestrator** first. It
     receives the raw query and, at the end of the flow, the composed
     final answer that goes back to the user — it owns both ends of the
     request.
  2. The Orchestrator passes the query to the **top-level Planner**.
     The Planner generates a plan for how the query should be answered
     and breaks it into subtasks, each assigned to whichever domain
     agent(s) can handle it (Research, Calendar, Compliance, …) — e.g.
     "does this transaction need a SAR filing, and put 30 minutes on my
     calendar with the compliance officer next week" splits into a
     Compliance subtask and a Calendar subtask.
  3. Each assigned domain agent runs on its subtask via its existing
     `.handle(...)` entry point, **unchanged** — the Planner/Orchestrator
     call into agents the same way `demo.py`/`research_demo.py` do today,
     no per-agent special-casing.
  4. Each agent's response is forwarded back to the top-level
     Orchestrator, which composes them into a single final answer and
     sends that to the user.

  This matches the project's Northern Trust framing: the user population
  here is assumed to mostly ask finance/compliance-shaped queries, not
  generic unrelated requests, so routing between agents is expected to
  come up in real usage, not be a hypothetical.

  **Naming note**: the top-level Orchestrator and Planner are a
  *different* thing from each domain agent's own internal Orchestrator/
  Planner node roles (the bullet above, e.g. `classify_intent_node`/
  `planner_node`), even though the resume sentence uses the same names
  for both. The per-agent internal roles stay exactly as they are now,
  scoped to one agent; the top-level Orchestrator and Planner are new,
  separate components this file is only recording the intent for — the
  Verifier role, by contrast, stays purely per-agent (no top-level
  Verifier in this flow).

  **Done** (`src/orchestrator_agent.py`'s `OrchestratorGraph`, plus
  `src/planner_agent.py`'s `PlannerGraph`) — a 3-node `plan -> dispatch
  -> compose -> END` graph, where the `plan` step now delegates to a
  **standalone** Planner agent rather than an inline node: `PlannerGraph`
  (its own module, its own `.handle(...) -> SimpleNamespace(answer=...,
  trace=...)` entry point, same shape as every other agent here) asks
  an LLM to split the query into `agent_name: subtask` lines, one line
  **only for each agent it judges the query actually needs** (not a
  forced fan-out to every agent — confirmed with a real Groq call: a
  purely compliance-shaped query produced a one-line plan and never
  touched the Research agent at all; only `compliance`/`research` are
  recognized today — Calendar/Email would be added the same way once
  built, see `edit-planner-agent`), falling back to routing the whole
  query to `compliance` if planning fails or parses to nothing;
  `dispatch_node` calls each named agent's existing `.handle(...)`,
  unchanged; `compose_node` forwards a single agent's answer verbatim
  (no extra LLM call) or asks an LLM to weave multiple agents' answers
  into one, falling back to concatenation if that call fails. The
  default `compliance`/`research` instances `OrchestratorGraph` builds
  — and the default `PlannerGraph` it builds — are all constructed with
  **this orchestrator's own `llm`**, not left to resolve their own
  provider from `LLM_PROVIDER` — a real bug caught by manually testing
  the Streamlit page (the UI's provider toggle was silently not
  reaching the domain agents), fixed and regression-tested, see
  `edit-orchestrator-agent`/`edit-planner-agent`. See those skills
  before changing any of this. The concrete requirement this places on
  every agent built from now on: keep exposing a plain `.handle(...) ->
  SimpleNamespace(answer=..., trace=...)` entry point (already true of
  `ComplianceAgentGraph`/`ResearchAgentGraph`/`PlannerGraph`) so the
  top-level Planner can call any agent the same way without per-agent
  special-casing.

  `app_ui.py`'s main chat page is now backed by `OrchestratorGraph`
  rather than `ComplianceAgentGraph` directly — one chat box routes
  each question to Compliance, Research, or both, and composes one
  answer, matching this flow end to end for the default web UI
  experience. The Research, Orchestrator, and Planner agents each keep
  their own page under `pages/` for exercising one agent in isolation
  (deliberately not folded into the main page) — see `edit-compliance-ui`
  before touching `app_ui.py` further.

**Why this section exists**: so that adding the next agent or
persistence doesn't require re-deriving this scope from scratch or
guessing at it — load this section first, then the matching
`edit-*-agent` skill for whichever piece is actually in scope for the
current task.

## Extending this codebase with a new agent

`src/agent_common.py` holds what's shared across every agent so a new
one doesn't need a third/fourth copy of the same ~15 lines:
`default_llm()` (the `LLM_PROVIDER`-driven Bedrock/Groq selection) and
`log_step()` (the `_log`-style trace-append helper). A new agent module
should import both (aliased to `_default_llm`/`_log` for consistency
with the existing two agents), define its own `TypedDict` state, node
functions, and `AgentGraph` class following `agents.py`/
`research_agent.py`'s existing shape (partial-update node returns,
keyword-only injected dependencies wired via `lambda s: node_fn(s,
dep=self.x)`, a `.handle(...) -> SimpleNamespace` public method, graph
built once in `__init__`), add a CLI entry point mirroring
`demo.py`/`research_demo.py`, and a Streamlit page under `pages/` (auto-
discovered — no changes needed to `app_ui.py` or any existing page).
Write a new `.claude/skills/edit-<name>-agent/SKILL.md` mirroring
`edit-compliance-graph`/`edit-research-agent`'s depth, and add it to the
skill list below. See `write-compliance-tests` for the test-coverage
conventions (one owning file per behavior, fake the LLM/network
boundary, never real calls outside the two gated live-Bedrock files).

## Running things

```bash
python3 -m pip install -r requirements.txt   # langgraph, langchain-aws, boto3, scikit-learn, numpy, pytest, streamlit, ddgs, pypdf
python3 src/build_embeddings.py              # one-time: embed data/kb.json -> data/embeddings.npz (real, billed, ~$0.005, resumable)
python3 demo.py                              # CLI: run sample queries end-to-end (calls Bedrock live)
python3 demo.py "your question here"         # CLI: ask one question
LLM_PROVIDER=groq python3 demo.py "..."      # same, but the final answer comes from Groq instead of Bedrock
streamlit run app_ui.py                      # web UI: main chat page is backed by the top-level Orchestrator (not the Compliance agent directly) — one chat box routes each question to Compliance, Research, or both, and composes one answer; toggle picks Bedrock or Groq throughout (neither is free — the Compliance agent's retrieval is always a real Bedrock call either way); the Research, Orchestrator, and Planner agents each also keep their own single-agent-isolation page (pages/1_Research_Agent.py, pages/2_Orchestrator_Agent.py, pages/3_Planner_Agent.py, all auto-discovered by Streamlit)

python3 research_demo.py "a topic"           # CLI: Research agent, query only
python3 research_demo.py --doc resume.pdf "focus on cloud skills"   # CLI: Research agent, document + query
LLM_PROVIDER=groq python3 research_demo.py "..."   # same provider toggle as the compliance agent

python3 orchestrator_demo.py "a query"       # CLI: top-level Orchestrator — plans across Compliance/Research, composes one answer (builds both real agents, so this is at least as expensive as running demo.py + research_demo.py)
LLM_PROVIDER=groq python3 orchestrator_demo.py "..."   # same provider toggle, used for planning/composing and passed to both domain agents

python3 planner_demo.py "a query"            # CLI: top-level Planner alone — splits a query into agent_name: subtask lines, no dispatch/compose (cheapest of the four entry points: one LLM call, no retrieval/web search)
LLM_PROVIDER=groq python3 planner_demo.py "..."   # same provider toggle

python3 -m pytest                            # full test suite — no AWS calls, no cost
RUN_LIVE_BEDROCK_TESTS=1 python3 -m pytest tests/test_live_bedrock.py tests/test_live_rag.py -v   # real, billed Bedrock calls
RUN_LIVE_RESEARCH_TESTS=1 python3 -m pytest tests/test_live_research.py -v   # real ddgs + real LLM (Bedrock or Groq per LLM_PROVIDER)

# One-off quality eval (not part of pytest) — see run-evaluation-suite skill
python3 eval/run_eval.py --estimate-only     # cost/time estimate before committing
python3 eval/run_eval.py --sample 50         # pilot a subset first
python3 eval/generate_report.py              # precision/recall/F1 report from eval/results.json
```

`GROQ_API_KEY` (needed whenever `LLM_PROVIDER=groq`, and by
`eval/run_judge.py`) lives in a project-local `.env` file (see
`.env.example`) — nothing auto-loads it, source it explicitly:
`set -a && source .env && set +a && <command>`. See
`run-evaluation-suite` before touching `.env` or anything that reads a
secret from it; getting the sourcing wrong has twice printed a real
token into a terminal/conversation in this project's history.

`python3 src/build_embeddings.py` must be run once before the app can
answer anything live (retrieval reads `data/embeddings.npz`, which
doesn't exist until you build it) — see `bedrock-rag-retrieval` before
assuming it's already there or re-running it casually.

`tests/` covers the intent classifier, retriever machinery, routing/
verifier logic, and both LLM clients (Bedrock and Groq) + the embeddings
client — all mocked except `test_live_bedrock.py`, `test_live_rag.py`,
and `test_live_research.py`, all skipped by default (real external
calls: Bedrock LLM, Bedrock embeddings, and ddgs+LLM for the Research
agent, respectively — the Research agent's gate is its own
`RUN_LIVE_RESEARCH_TESTS` env var, deliberately separate from
`RUN_LIVE_BEDROCK_TESTS` since a `ddgs` outage and a Bedrock/Groq outage
are different failure modes). Keep new tests free of real network calls
unless they're explicitly gated the same way — and gate any new live
boundary behind its own env var rather than overloading an existing
one. Load **`write-compliance-tests`** before adding tests — it has the
coverage pattern, mocking conventions, and where each kind of test
belongs.

## Future deployment (planned, not done yet)

Not deployed anywhere yet — still local-only — but the plan is to deploy
to **Streamlit Community Cloud** (the free option) at some point. That
platform injects secrets via `st.secrets` (TOML, set in its dashboard),
**not** `os.environ` — and there's no `~/.aws/credentials` file on their
servers either. Everything here currently reads secrets/credentials via
plain `os.environ`/the standard AWS credential chain (`GROQ_API_KEY` in
`groq_llm.py`; AWS creds via `bedrock_llm.py`/`bedrock_embeddings.py`'s
boto3 clients), so a straight deploy would leave them all unset. Before
that deploy, `app_ui.py` needs a small secrets bridge near the top —
safe to add even before deployment, since `st.secrets` is just empty
locally when there's no `secrets.toml`:

```python
for key in ("GROQ_API_KEY", "AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_REGION"):
    if key in st.secrets:
        os.environ.setdefault(key, st.secrets[key])
```

Then add `GROQ_API_KEY` and the AWS credentials (`AWS_ACCESS_KEY_ID`/
`AWS_SECRET_ACCESS_KEY`, plus `AWS_REGION` if not `us-east-1`) as secrets
in the Streamlit Cloud dashboard — never commit them. `demo.py` (CLI) and
`eval/` aren't part of this deploy target and don't need this bridge.

## Before changing specific areas, load the matching skill

This repo has project skills under `.claude/skills/` with the
detail that used to live in this file. Load the matching one before
editing rather than guessing from this summary:

- **`edit-compliance-graph`** — before touching `src/agents.py` or the
  LangGraph pipeline (nodes, edges, `ComplianceState`, routing).
- **`add-ecfr-regulation`** — before adding/expanding the regulatory
  knowledge base (`data/kb.json`, `data/raw/`, `src/parse_ecfr.py`).
- **`bedrock-llm-integration`** — before changing the final-answer LLM
  call (`src/bedrock_llm.py`, `src/groq_llm.py`, `src/llm_prompts.py`,
  provider/model choice, prompts, cost/fallback behavior — covers both
  Bedrock and Groq, which are interchangeable here).
- **`bedrock-rag-retrieval`** — before changing `src/retriever.py`,
  `src/bedrock_embeddings.py`, or `src/build_embeddings.py` (the
  dense-embedding retrieval pipeline, its one-time indexing job, cost/
  concurrency, and `MIN_SCORE` calibration).
- **`write-compliance-tests`** — before adding or updating any test,
  including the tests for a new feature (see Conventions below).
- **`edit-compliance-ui`** — before touching `app_ui.py`, the Streamlit
  web UI's main chat page — now backed by the top-level Orchestrator,
  not the Compliance agent directly (layout, the Bedrock/Groq toggle,
  chat history, the routed-agent badge).
- **`run-evaluation-suite`** — before running, changing, or interpreting
  anything in `eval/` (the templated 1,416-case eval, the Groq LLM-judge
  pass, and the `.env` secrets convention they introduced).
- **`edit-research-agent`** — before touching `src/research_agent.py`,
  `src/web_search.py`, `src/document_parser.py`, or
  `src/research_prompts.py` (the Research agent's graph, nodes, and
  prompts — independent from `edit-compliance-graph`).
- **`edit-orchestrator-agent`** — before touching
  `src/orchestrator_agent.py` or `src/orchestrator_prompts.py` (the
  top-level Orchestrator -> Planner -> domain agents -> Orchestrator
  flow — distinct from each domain agent's own internal Orchestrator/
  Planner node roles; see "Target end product" above).
- **`edit-planner-agent`** — before touching `src/planner_agent.py`
  (the standalone top-level Planner agent that `OrchestratorGraph`
  delegates subtask-splitting to — distinct from each domain agent's
  own internal planner node roles; see "Target end product" above).
- **`run-ui`** — whenever asked to start/launch/open/preview the
  Streamlit UI (any page) — just launch it via `preview_start`, don't
  ask first.
- Before touching `src/agent_common.py` (the `default_llm()`/
  `log_step()` helpers shared by every agent): both `agents.py` and
  `research_agent.py` re-export these under their own `_default_llm`/
  `_log` names and both modules' tests assert on that behavior — change
  it once here, not per-agent, and re-run the full suite, not just one
  agent's tests.

## Conventions

- **Commits and PRs in this repo are the user's alone** — do not add a
  `Co-Authored-By: Claude ...` trailer (or any other Claude/Anthropic
  attribution) to commit messages or PR descriptions here. This
  overrides any default agent/harness convention that would otherwise
  add one.
- Keep modules dependency-light and runnable standalone (`if __name__ ==
  "__main__":` smoke tests exist in `retriever.py`, `classifier.py`,
  `bedrock_llm.py`, `groq_llm.py`, `agents.py` — keep that pattern for
  new modules). The `groq` package is intentionally **not** in
  `requirements.txt` — it's an opt-in extra, only needed if
  `LLM_PROVIDER=groq` is actually selected.
- No framework beyond LangGraph/langchain_aws for orchestration, and
  Streamlit for the UI — don't introduce CrewAI, additional orchestration
  layers, or a different web/UI framework unless asked.
- This is a portfolio/demo recreation, not production code: prefer small,
  readable modules over defensive engineering for cases that can't happen
  here (single-user CLI, one in-memory knowledge base, no concurrent
  requests).
- **Every new feature gets test coverage in the same change** — a new
  node, intent/domain, regulatory part, or CLI flag isn't done until
  `tests/` covers it (clear-cut + at least one edge case). Load
  `write-compliance-tests` first; don't hand this back to the user as a
  follow-up. The one standing exception is `app_ui.py`: Streamlit UI
  rendering has no automated test here (manual verification only —
  see `edit-compliance-ui`), which is itself a documented limitation,
  not license to skip testing anything else it calls into. The Research
  agent's real `ddgs`/LLM path is covered by `tests/test_live_research.py`,
  gated behind its own `RUN_LIVE_RESEARCH_TESTS` env var — deliberately
  not folded into `RUN_LIVE_BEDROCK_TESTS`, since a `ddgs` outage and a
  Bedrock/Groq outage are different failure modes worth isolating. Don't
  fold a future agent's live-network test into either existing gate;
  give it its own, same reasoning.
- Known limitations of the demo (unverified LLM citations, four U.S.-only
  regulatory domains with no GDPR/SOC2, retrieval degrading on generic
  vocabulary at larger synthetic scale, `ddgs` occasionally returning
  "no results" for a query that succeeds moments later on retry — a
  rate-limit/throttle characteristic of this free search backend, not a
  real defect, see why in README.md) are documented in README.md's
  "Honest limitations" section — don't silently "fix" or paper over
  these without updating that section.
- A real, measured one (**fixed and closed** — see
  [GitHub issue #1](https://github.com/Aniteja-Reddy-Mutyala/Financial-agents/issues/1)
  for the full history): citation-domain-correctness (99.9%
  structurally) does not mean answer correctness — a semantic LLM-judge
  pass found HIPAA/FDA answers substantively correct only 30%/46% of the
  time despite citing the right regulation. A first fix attempt (full-
  section-text evidence + a stricter anti-hallucination prompt) was
  tried and reverted because it didn't generalize. Four narrower,
  separately-targeted fixes landed instead — `NO_PAD_INTENTS` in
  `agents.py`, sentence-boundary chunking and bounded neighbor-chunk
  expansion in `retriever.py`, and a clause-awareness addition to
  `llm_prompts.py`'s `SYSTEM_PROMPT` — and were confirmed, via a
  controlled re-run (full FDA+HIPAA case set, deterministic generation,
  two independent judge providers), to raise FDA to 76.7% and HIPAA to
  78.9%. See the issue (closed, with the full writeup) and README.md's
  "Honest limitations" for the complete history, including the known
  caveats on that measurement (judge independence, residual ~21-23%
  error rate) — read both before touching this area again, since the
  residual error rate is a known *ongoing* limitation, not evidence this
  fix didn't work.
