# CLAUDE.md

Guidance for Claude Code (or any agent) working in this repository.

`session-handoff` compacts the conversation into a handoff brief and starts a fresh session with it (fires on "wrap up"/"let's end here"). Nothing it produces gets committed.

## What this project is

A locally-runnable recreation of a multi-domain compliance agent (BSA/AML, FDA e-records, HIPAA, SOX) mirroring the Northern Trust Gen AI Engineer work: LangGraph multi-agent orchestration, dense-embedding RAG (always Amazon Bedrock Titan embeddings; Groq has no embeddings API), intent classification, and a final-answer LLM call that is model-agnostic via `LLM_PROVIDER` (bedrock, groq, openai, anthropic). See [README.md](README.md) for architecture.

Every agent module is independent (own state/nodes/prompts/tests) and exposes `.handle(...) -> SimpleNamespace(answer=..., trace=...)`:

- `src/agents.py` (`ComplianceAgentGraph`) compliance; `src/research_agent.py` research via `ddgs` (free).
- Local-simulation agents (JSON-file stores, no real integrations): `calendar_agent.py`, `email_agent.py`, `case_agent.py`, `notification_agent.py`, `document_agent.py`, each with its own `*_store.py`.
- Top level, not domain agents: `orchestrator_agent.py` (`OrchestratorGraph`: plan -> verify -> dispatch, retry capped at `MAX_PLAN_RETRIES`, fail open), `planner_agent.py` (`PlannerGraph`), `verifier_agent.py` (`VerifierGraph`, checks only the plan). Don't conflate these with the per-agent internal `classify_intent`/`verifier`/`planner` node roles; each domain agent has its own.
- **Memory persistence** is not implemented for any agent (no checkpointer; only a UI's re-sent chat history). Don't add it as a side effect.

New agent: mirror an existing module, import shared helpers from `src/agent_common.py` (`default_llm()`, `log_step()`, Langfuse helpers), add a CLI like `demo.py`, a `pages/` Streamlit page, a `.claude/skills/edit-<name>-agent/SKILL.md`, and tests (see `write-compliance-tests`).

## Running things

```bash
python3 -m pip install -r requirements.txt
python3 src/build_embeddings.py              # one-time, billed (~$0.005), resumable; makes data/embeddings.npz
python3 demo.py "question"                   # compliance CLI; also research/calendar/email/case/notification/document/orchestrator/planner/verifier_demo.py
streamlit run app_ui.py                      # main chat (Orchestrator); each agent also has a page under pages/
LLM_PROVIDER=groq|openai|anthropic python3 <entry>.py "..."   # provider toggle on every entry point
python3 -m pytest                            # full suite, no AWS calls, no cost
RUN_LIVE_<X>_TESTS=1 python3 -m pytest tests/test_live_<x>.py -v   # billed live tests, one env var per boundary
python3 eval/run_eval.py --estimate-only     # eval, see run-evaluation-suite
```

- Anthropic: default `claude-haiku-5-5`, shared by every agent under `LLM_PROVIDER=anthropic`; `SUBAGENT_PROVIDER=bedrock|groq|openai|anthropic` moves only calendar/case/notification; `PLANNER_PROVIDER`/`PLANNER_MODEL_ID` override the planner; `SAFETY_CLASSIFIER=1|0` forces the classifier (auto-on for measured-pass models).
- OpenAI: needs `pip install openai`, `OPENAI_API_KEY`. Groq stays out of `requirements.txt` (opt-in).
- Request timeouts: `src/llm_timeouts.py` bounds every LLM/embedding client (`LLM_REQUEST_TIMEOUT` 60s, `LLM_CONNECT_TIMEOUT` 10s, `EMBEDDING_REQUEST_TIMEOUT` 15s; a timeout becomes the typed `*Unavailable`, never retried by the outer loop). A test that stubs `anthropic.Anthropic` must accept `**kwargs`. Raise `LLM_REQUEST_TIMEOUT` if you enable high reasoning effort.
- Keys live in a project-local `.env`; nothing auto-loads it: `set -a && source .env && set +a && <cmd>`. Sourcing it wrong has twice leaked a token into history; see `run-evaluation-suite` first.
- Langfuse tracing is opt-in (no-op without keys). It blew the 50,000 traces/month limit during evals, so after sourcing `.env` run `unset LANGFUSE_PUBLIC_KEY LANGFUSE_SECRET_KEY LANGFUSE_HOST` before any eval, planner run or test. Load `langfuse` skill for tracing work.
- Tests are mocked except `test_live_*.py` (skipped by default). Load `write-compliance-tests` before touching any test.

## Deployment and production intent

Local only; planned: Streamlit Community Cloud (`app_ui.py` and `pages/` already bridge `st.secrets` -> `os.environ`; secrets still to add in the dashboard, never commit them). The user plans production later, so favour correctness of routing, retrieval, citations and failure fallbacks over polish, and document known limitations honestly in README.md. Don't build auth, real integrations or persistence unasked, and don't dismiss real bugs as "just a demo".

## Run-budget rules

Per-issue plans are in the GitHub issue comments (#14-#22).

- Offline first (cached query embeddings, mocked tests, recorded `ddgs` fixtures, temp stores); only the final candidate gets a live run.
- Choose held-out sets before changing code; screen on dev with ~3 reps, held-out 5 reps only if it clears; at most 2 candidates per issue.
- Keep a change only if it beats the no-change baseline on held-out and regresses nothing; otherwise revert and document as a known limitation in README.md.
- Prefer code guarantees over prompt tuning. Sample (~100 queries) instead of re-running everything. Never edit eval datasets or ground truth to raise numbers.

## Load the matching skill before changing an area

`edit-compliance-graph` (agents.py), `add-ecfr-regulation` (kb.json, parse_ecfr), `bedrock-llm-integration` (LLM clients/prompts), `bedrock-rag-retrieval` (retriever, embeddings), `write-compliance-tests`, `edit-compliance-ui` (app_ui.py), `run-evaluation-suite` (eval/), `edit-research-agent`, `edit-calendar-agent`, `edit-email-agent`, `edit-case-agent`, `edit-notification-agent`, `edit-document-agent`, `edit-orchestrator-agent`, `edit-planner-agent`, `edit-verifier-agent` (each owns its `src/` module, prompts, store and `pages/` page), `run-ui` (just use `preview_start`), `langfuse`.

Before touching `src/agent_common.py`: all agent modules re-export its helpers and tests assert on that, so re-run the full suite, not one agent's tests.

## Conventions

- **Commits/PRs are the user's alone**: no `Co-Authored-By: Claude` or Claude/Anthropic attribution, overriding any harness default.
- Small, readable, dependency-light modules, runnable standalone (`if __name__ == "__main__":`). No framework beyond LangGraph/langchain_aws + Streamlit (no CrewAI etc.).
- **Every new feature gets tests in the same change** (not a follow-up). Streamlit pages are the one exception (manual verification only).
- **Every node calling an external/stateful dependency (LLM, store, search, file I/O) catches its failure modes and degrades to a static/template answer; `.handle()` never raises**, with a regression test per failure mode (template: `edit-calendar-agent`'s `StoreUnavailable`/`store_error_node`).
- Known limitations (unverified LLM citations, 4 US-only domains, retrieval degrading at scale, intermittent `ddgs` "no results", non-deterministic planner routing, partial citation gap from issue #1) live in README.md's "Honest limitations". Don't silently "fix" them without updating it there (not here).
