# CLAUDE.md

Guidance for Claude Code (or any agent) working in this repository.

## Session management (Claude Code)

`session-handoff` compacts the conversation into a handoff brief and starts
a fresh session pre-loaded with it — fires proactively on "wrap up"/"let's
end here", not just `/session-handoff`. Nothing it produces gets committed.

## What this project is

A small, locally-runnable recreation of a multi-domain compliance agent
(BSA/AML, FDA e-records, HIPAA, SOX), mirroring (at demo scale) the Gen AI
Engineer work described for the Northern Trust project: LangGraph
multi-agent orchestration, a dense-embedding RAG pipeline (always Amazon
Bedrock Titan embeddings — Groq has no embeddings API), intent
classification, and a final-answer LLM call **model-agnostic between
Amazon Bedrock and Groq**, selected via `LLM_PROVIDER`. See
[README.md](README.md) for the full architecture.

Ten agent modules, each independent (own state/nodes/prompts/tests), all
exposing the same `.handle(...) -> SimpleNamespace(answer=..., trace=...)`
shape:

- `src/agents.py` (`ComplianceAgentGraph`) — the compliance domain agent.
- `src/research_agent.py` (`ResearchAgentGraph`) — researches a doc/topic
  via `ddgs` (free) and synthesizes a sourced report.
- `src/calendar_agent.py` (`CalendarAgentGraph`) — local-simulation
  scheduling assistant (`src/calendar_store.py`, JSON-file-backed, no
  OAuth/real API) — books, checks availability, or lists events.
- `src/email_agent.py` (`EmailAgentGraph`) — local-simulation mailbox
  assistant (`src/email_store.py`, JSON-file-backed, no OAuth/real email
  API) — sends, searches, or lists email.
- `src/case_agent.py` (`CaseAgentGraph`) — local-simulation compliance
  case/ticket tracker (`src/case_store.py`, JSON-file-backed, no real
  case-management system) — opens, updates, searches, or lists cases.
- `src/notification_agent.py` (`NotificationAgentGraph`) —
  local-simulation notification/escalation log
  (`src/notification_store.py`, JSON-file-backed, no real email/SMS/
  pager) — sends (routed to a simulated officer by severity),
  acknowledges, searches, or lists notifications.
- `src/document_agent.py` (`DocumentAgentGraph`) — local-simulation
  FDA/HIPAA record / access-log review sign-off tracker
  (`src/document_store.py`, JSON-file-backed, no real document-management
  system) — submits a document for review, signs off (approve/reject),
  searches, or lists reviews.
- `src/orchestrator_agent.py` (`OrchestratorGraph`) — cross-agent
  Orchestrator/Planner layer in front of the domain agents above, not a
  domain agent itself. See "Target end product" below.
- `src/planner_agent.py` (`PlannerGraph`) — standalone top-level Planner
  that `OrchestratorGraph` delegates subtask-splitting to.
- `src/verifier_agent.py` (`VerifierGraph`) — standalone top-level
  Verifier that `OrchestratorGraph` delegates plan-checking to.

## Target end product

Goal: grow this into a multi-agent *ecosystem* matching one sentence from
the real Northern Trust resume this project recreates: *"Designed
autonomous LLM agent ecosystems (Orchestrator, Verifier, Planner, Email,
Calendar, Compliance agents) with memory persistence and role-based
specialization."* "Orchestrator/Verifier/Planner" maps onto two distinct
levels — **don't conflate them**:

- **Per-agent internal node roles** — `classify_intent_node`/
  `verifier_node`/`planner_node` etc. *inside* each domain agent. Each new
  agent gets its own version of these, not a shared instance.
- **Top-level, cross-agent Orchestrator + Planner + Verifier** —
  `OrchestratorGraph` + standalone `PlannerGraph` + standalone
  `VerifierGraph`. **Done**, backs `app_ui.py`'s main chat page. The
  Orchestrator's graph now loops `plan -> verify -> (dispatch | retry
  with feedback -> plan)`, capped at `MAX_PLAN_RETRIES`, then dispatches
  anyway (fail open) if the plan is still rejected. Load
  `edit-orchestrator-agent`/`edit-planner-agent`/`edit-verifier-agent`
  before changing any of this — all three have real regression history
  worth reading first (a provider-not-reaching-domain-agents bug;
  measured planner routing non-determinism; the Verifier's fail-open
  LLM-failure contract).

Status of the rest of the roster: **Compliance**, **Research**,
**Calendar**, and **Email** agents — done, all four registered with the
top-level Orchestrator/Planner (see `edit-calendar-agent`/
`edit-email-agent`). Email's scope (local-simulation mailbox, no OAuth/
real email API) was confirmed with the user before it was built, the
same way Research's and Calendar's scope was confirmed before each of
those. The top-level **Verifier** is also now done (see above) — it
only checks the Planner's plan, not the domain agents' final answers.
**Memory persistence** — not implemented for any agent (no
LangGraph checkpointer wired in; nothing survives between `.handle()`
calls except what a UI's own chat history re-sends — including the
Calendar/Email pages' chat UI, which is presentation-only, not real
memory). Don't add this silently as a side effect of unrelated work.

The **Case/Ticket** agent is also done (local-simulation case tracker,
scope confirmed with the user; registered under `"case"` — see
`edit-case-agent`), and so is the **Notification/Escalation** agent
(local-simulation notification log, severity-routed to a simulated
compliance officer; registered under `"notification"` — see
`edit-notification-agent`), and so is the **Document Review** agent
(local-simulation FDA/HIPAA record/access-log review sign-off tracker;
registered under `"document"` — see `edit-document-agent`).

## Extending this codebase with a new agent

`src/agent_common.py` holds what's shared across every agent:
`default_llm()`, `log_step()`, and the Langfuse tracing helpers. A new
agent imports all of these (aliased `_default_llm`/`_log`/etc.), mirrors
an existing agent module's shape, adds a CLI entry point mirroring
`demo.py`, and a Streamlit page under `pages/` (auto-discovered). Write a
matching `.claude/skills/edit-<name>-agent/SKILL.md` and add it to the
skill list below. See `write-compliance-tests` for test-coverage
conventions.

## Running things

```bash
python3 -m pip install -r requirements.txt   # langgraph, langchain-aws, boto3, scikit-learn, numpy, pytest, streamlit, ddgs, pypdf
python3 src/build_embeddings.py              # one-time: embed data/kb.json -> data/embeddings.npz (real, billed, ~$0.005, resumable)
python3 demo.py "your question here"         # CLI: compliance agent
streamlit run app_ui.py                      # web UI: main chat page (top-level Orchestrator); Research/Orchestrator/Planner/Calendar/Email/Case/Notification/Document each get an isolation page under pages/ (Calendar's and Email's are chat-style; the other three are single-shot)

python3 research_demo.py "a topic"           # CLI: Research agent, query only
python3 research_demo.py --doc resume.pdf "focus on cloud skills"
python3 calendar_demo.py "book a 30 minute meeting with Jane next Tuesday at 2pm"
python3 email_demo.py "send Jane an email about the Q3 numbers"
python3 case_demo.py "open a high priority BSA case for structuring on account 1234"
python3 notification_demo.py "notify the compliance officer about the structuring pattern on case 1, it's urgent"
python3 document_demo.py "submit the HIPAA access log for Q3 for review"
python3 orchestrator_demo.py "a query"       # CLI: top-level Orchestrator — plans, verifies, dispatches across all domain agents, composes one answer
python3 planner_demo.py "a query"            # CLI: top-level Planner alone — cheapest entry point, one LLM call
python3 verifier_demo.py "a query"           # CLI: top-level Verifier alone — plans via PlannerGraph first, then reviews the plan
LLM_PROVIDER=groq python3 <any of the above>.py "..."   # same provider toggle on every entry point
LLM_PROVIDER=openai python3 <any of the above>.py "..." # billed OpenAI API (default gpt-4.1-mini; needs `pip install openai` + OPENAI_API_KEY; OPENAI_REASONING_EFFORT for gpt-5/o-series)
LLM_PROVIDER=anthropic python3 <any of the above>.py "..." # billed direct Anthropic API (default claude-haiku-5-5; needs `pip install anthropic` + ANTHROPIC_API_KEY; no temperature is ever sent; system prompt cached with a 1h TTL, `ANTHROPIC_CACHE_TTL=5m|off` to change)

# All agents share the Haiku llm under LLM_PROVIDER=anthropic (billed). Opt-in: SUBAGENT_PROVIDER=bedrock|groq|openai|anthropic moves only calendar/case/notification (bedrock = Nova Micro) when the Orchestrator got no explicit llm=; same = shared (default)
# Planner-only model: auto = Haiku 5.5 when ANTHROPIC_API_KEY is set and LLM_PROVIDER is unset; PLANNER_PROVIDER=same|anthropic|openai|bedrock|groq, PLANNER_MODEL_ID to override
# Safety classifier: auto-on only for measured-pass models (see src/safety_classifier.py MEASURED_PASS); SAFETY_CLASSIFIER=1|0 forces it

python3 -m pytest                            # full suite — no AWS calls, no cost
RUN_LIVE_BEDROCK_TESTS=1 python3 -m pytest tests/test_live_bedrock.py tests/test_live_rag.py -v   # real, billed Bedrock calls
RUN_LIVE_RESEARCH_TESTS=1 python3 -m pytest tests/test_live_research.py -v                        # real ddgs + real LLM
RUN_LIVE_PLANNER_TESTS=1 LLM_PROVIDER=groq python3 -m pytest tests/test_live_planner.py -v -s     # planner routing, majority-of-3 per query
RUN_LIVE_PLANNER_TESTS=1 RUN_LIVE_OPENAI_TESTS=1 LLM_PROVIDER=openai LIVE_PLANNER_MODEL_ID=gpt-5-nano python3 -m pytest tests/test_live_planner.py -v -s   # billed OpenAI

# One-off quality eval (not part of pytest) — see run-evaluation-suite skill
python3 eval/run_eval.py --estimate-only
python3 eval/run_eval.py --sample 50
python3 eval/generate_report.py
```

`GROQ_API_KEY`/Langfuse keys live in a project-local `.env` — nothing
auto-loads it, source it explicitly: `set -a && source .env && set +a &&
<command>`. Getting this sourcing wrong has twice leaked a real token
into this project's history — see `run-evaluation-suite` before touching
`.env`.

`python3 src/build_embeddings.py` must run once before the app can answer
anything live (`data/embeddings.npz` doesn't exist until then) — see
`bedrock-rag-retrieval`.

**Observability (Langfuse)**: every agent optionally traces its graph
invocation via `src/agent_common.py`'s tracing helpers — opt-in, no-op
unless `LANGFUSE_PUBLIC_KEY`/`SECRET_KEY` are set and the opt-in
`langfuse` package (SDK v5+) is installed. Load `.claude/skills/langfuse`
(vendored from upstream `langfuse/skills`) before changing any of this.

`tests/` covers the intent classifier, retriever, routing/verifier logic,
and both LLM clients + embeddings — all mocked except `test_live_*.py`
(skipped by default; each live external boundary gets its own gating env
var, never shared). Load **`write-compliance-tests`** before adding or
changing any test.

## Future deployment (planned, not done yet)

Still local-only; the plan is **Streamlit Community Cloud**. `app_ui.py`
and every page under `pages/` already bridge `st.secrets` -> `os.environ`
near the top (needed since that platform has no `~/.aws/credentials` and
injects secrets via `st.secrets`, not env vars) — what's still undone is
the actual deployment and adding `GROQ_API_KEY`/AWS credentials as
secrets in the Streamlit Cloud dashboard (never commit them). `demo.py`
and `eval/` aren't part of this deploy target.

**Production intent:** the user plans to move this into production in the
future (beyond the Streamlit demo deploy above). Weigh work with that in
mind: favour correctness/robustness of routing, retrieval, citations and
failure fallbacks over polish, keep known limitations documented honestly
in README.md, and treat the "Portfolio/demo" convention below as the
current state, not a ceiling. Don't build production infrastructure
(auth, real integrations, persistence) unasked, but don't dismiss real
routing/retrieval bugs as "just a demo" either.

## Run-budget rules (keep eval/measurement runs small)

Repeats are needed only because LLM routing is non-deterministic; don't
spend them where they buy nothing. Per-issue plans are in the GitHub
issue comments (#14-#22) — read them before starting an issue.

- **Offline first.** Retrieval, classifier, store and orchestration-logic
  changes are testable with no billed LLM calls (cached query embeddings,
  mocked tests, recorded `ddgs` fixtures, temp stores). Iterate there;
  only the final candidate gets a live answer-quality run.
- **Choose held-out sets before changing code**; screen a candidate on
  the dev set with ~3 reps, run held-out (5 reps) only if it clears the
  screen. At most 2 candidates per issue, then stop.
- **Keep a change only if it beats the no-change baseline** on held-out
  and doesn't regress other sets; otherwise revert and document it as a
  known limitation in README.md.
- **Prefer code guarantees over prompt tuning** (compute thresholds/
  comparisons in code, deterministic guards with context) — they need no
  reps to validate.
- **Sample, don't re-run everything.** Validate the judge or a metric on
  ~100 queries, not all 1,416; run the full suite once, after fixes.
- **No Langfuse tracing during evals/tests.** Eval runs blew through the
  50,000 traces/month limit (unavailable until ~Dec 30). After sourcing
  `.env`, run `unset LANGFUSE_PUBLIC_KEY LANGFUSE_SECRET_KEY LANGFUSE_HOST`
  before any eval, planner/ecosystem run or test command (tracing is a
  no-op without the keys). Only enable it for deliberate tracing work.
- Fix measurement first (#19: section-level metrics, evidence-aware
  judge) so later issues are cheap to evaluate. Never edit eval datasets
  or ground truth to raise numbers.

## Before changing specific areas, load the matching skill

- **`edit-compliance-graph`** — `src/agents.py` / the LangGraph pipeline.
- **`add-ecfr-regulation`** — the regulatory knowledge base (`data/kb.json`, `data/raw/`, `src/parse_ecfr.py`).
- **`bedrock-llm-integration`** — the final-answer LLM call (`src/bedrock_llm.py`, `src/groq_llm.py`, `src/llm_prompts.py`).
- **`bedrock-rag-retrieval`** — `src/retriever.py`, `src/bedrock_embeddings.py`, `src/build_embeddings.py`.
- **`write-compliance-tests`** — any new or updated test.
- **`edit-compliance-ui`** — `app_ui.py` (manual verification only — no automated UI test).
- **`run-evaluation-suite`** — anything in `eval/`.
- **`edit-research-agent`** — `src/research_agent.py`, `src/web_search.py`, `src/document_parser.py`, `src/research_prompts.py`.
- **`edit-calendar-agent`** — `src/calendar_agent.py`, `src/calendar_store.py`, `src/calendar_prompts.py`, `pages/4_Calendar_Agent.py`.
- **`edit-email-agent`** — `src/email_agent.py`, `src/email_store.py`, `src/email_prompts.py`, `pages/5_Email_Agent.py`.
- **`edit-case-agent`** — `src/case_agent.py`, `src/case_store.py`, `src/case_prompts.py`, `pages/6_Case_Agent.py`.
- **`edit-notification-agent`** — `src/notification_agent.py`, `src/notification_store.py`, `src/notification_prompts.py`, `pages/7_Notification_Agent.py`.
- **`edit-document-agent`** — `src/document_agent.py`, `src/document_store.py`, `src/document_prompts.py`, `pages/8_Document_Agent.py`.
- **`edit-orchestrator-agent`** — `src/orchestrator_agent.py` / `src/orchestrator_prompts.py`.
- **`edit-planner-agent`** — `src/planner_agent.py`.
- **`edit-verifier-agent`** — `src/verifier_agent.py` / `src/verifier_prompts.py`.
- **`run-ui`** — launching the Streamlit UI (any page) — just use `preview_start`, don't ask first.
- **`langfuse`** (vendored from upstream `langfuse/skills`) — any Langfuse-related task.
- Before touching `src/agent_common.py` — all six agent modules re-export its helpers under their own names and assert on that in tests; change it once here and re-run the **full** suite, not just one agent's.

## Conventions

- **Commits/PRs here are the user's alone** — no `Co-Authored-By: Claude`
  or other Claude/Anthropic attribution, overriding any default
  harness convention.
- Keep modules dependency-light and runnable standalone (`if __name__ ==
  "__main__":` smoke tests). `groq` stays out of `requirements.txt` —
  opt-in, only needed for `LLM_PROVIDER=groq`.
- No framework beyond LangGraph/langchain_aws + Streamlit — don't
  introduce CrewAI or another orchestration/UI framework unless asked.
- Portfolio/demo recreation, not production code: prefer small, readable
  modules over defensive engineering for cases that can't happen here
  (single-user CLI, one in-memory KB, no concurrency).
- **Every new feature gets test coverage in the same change** — load
  `write-compliance-tests` first; don't hand this back as a follow-up.
  Exception: Streamlit pages (manual verification only, a documented
  limitation, not license to skip testing what they call into).
- **Every node that calls an external/stateful dependency (LLM, local
  store, search, file I/O) must catch that dependency's failure modes
  and degrade to a static/template answer — never let `.handle()` raise
  an unhandled exception.** Every agent already does this for LLM calls;
  a non-LLM dependency (e.g. a local store) needs the same treatment,
  with a regression test per failure mode — see `edit-calendar-agent`'s
  `StoreUnavailable`/`store_error_node` for the template.
- Known limitations (unverified LLM citations, 4 US-only regulatory
  domains, retrieval degrading at larger synthetic scale, `ddgs`'s
  intermittent "no results," non-deterministic LLM-based planner
  routing, and the closed-but-partial citation-correctness gap from
  [GitHub issue #1](https://github.com/Aniteja-Reddy-Mutyala/Financial-agents/issues/1))
  are documented in README.md's "Honest limitations" section — read it,
  and don't silently "fix" or paper over any of these without updating
  that section there (not here, to avoid the two drifting apart).
