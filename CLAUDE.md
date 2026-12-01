# CLAUDE.md

Guidance for Claude Code (or any agent) working in this repository.

## Session management (Claude Code)

`session-handoff` (`.claude/skills/session-handoff/SKILL.md`) compacts the
current conversation into a handoff brief and starts a fresh session
pre-loaded with it. Fires proactively on phrasing like "wrap up" or "let's
end here", not just on an explicit `/session-handoff` invocation. Nothing
it produces gets committed — the brief only lives in the new session's
starting prompt (plus an optional OS-temp-directory copy).

## What this project is

A small, locally-runnable recreation of a multi-domain compliance agent
(BSA/AML, FDA e-records, HIPAA, SOX), mirroring (at demo scale) the Gen AI
Engineer work described for the Northern Trust project: LangGraph
multi-agent orchestration, a dense-embedding RAG pipeline (always Amazon
Bedrock Titan embeddings — Groq has no embeddings API), intent
classification, and a final-answer LLM call **model-agnostic between
Amazon Bedrock and Groq**, selected via `LLM_PROVIDER`. See
[README.md](README.md) for the full architecture.

Five agent modules, each independent (own state/nodes/prompts/tests), all
exposing the same `.handle(...) -> SimpleNamespace(answer=..., trace=...)`
shape:

- `src/agents.py` (`ComplianceAgentGraph`) — the compliance domain agent.
- `src/research_agent.py` (`ResearchAgentGraph`) — second domain agent:
  given a doc/topic, researches up to 3 things via `ddgs` (free) and
  synthesizes a sourced report. Shares `agent_common.py`'s LLM-provider
  pattern, not a node bolted onto `ComplianceAgentGraph`.
- `src/calendar_agent.py` (`CalendarAgentGraph`) — third domain agent:
  local-simulation calendar (`src/calendar_store.py`, JSON-file-backed,
  no OAuth/real API) with a scheduling-assistant capability — parses a
  request, checks availability, books or proposes alternatives, or
  lists events. Last planned domain agent still outstanding: an Email
  agent — see "Target end product" below, confirm scope first.
- `src/orchestrator_agent.py` (`OrchestratorGraph`) — cross-agent
  Orchestrator/Planner layer in front of Compliance/Research/Calendar/
  future domain agents, not a domain agent itself. See "Target end
  product" below.
- `src/planner_agent.py` (`PlannerGraph`) — standalone top-level Planner
  that `OrchestratorGraph` delegates subtask-splitting to.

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
- **Top-level, cross-agent Orchestrator + Planner** — `OrchestratorGraph`
  (`plan -> dispatch -> compose`) + standalone `PlannerGraph`: one call per
  query, Planner splits it into per-agent subtasks, each named agent runs
  via its unchanged `.handle(...)`, Orchestrator composes the results.
  **Done.** `app_ui.py`'s main chat page is backed by this, not
  `ComplianceAgentGraph` directly. Load `edit-orchestrator-agent`/
  `edit-planner-agent` (and git log) before changing any of this — it has
  real regression history (a `LLM_PROVIDER`-not-reaching-domain-agents bug,
  fixed).

Status of the rest of the roster: **Compliance**, **Research**, and
**Calendar** agents — done, all three registered with the top-level
Orchestrator/Planner (see `edit-calendar-agent`). **Email agent** —
planned, not built; confirm scope with the user first (real-service vs.
local-simulation) before starting it, the same way Research's and
Calendar's scope was confirmed before each was built. **Memory
persistence** — not implemented for any agent (no LangGraph checkpointer
wired in yet; nothing survives between `.handle()` calls except what a
UI's own chat history re-sends). Don't add either silently as a side
effect of unrelated work.

## Extending this codebase with a new agent

`src/agent_common.py` holds what's shared across every agent:
`default_llm()` (the `LLM_PROVIDER`-driven Bedrock/Groq selection),
`log_step()` (trace-append helper), and the Langfuse tracing helpers (see
below). A new agent imports all of these (aliased `_default_llm`/`_log`/
etc., matching the existing agents), mirrors `agents.py`/
`research_agent.py`'s shape (`TypedDict` state, node functions, an
`AgentGraph` class, `.handle(...) -> SimpleNamespace`, graph built once in
`__init__`), adds a CLI entry point mirroring `demo.py`, and a Streamlit
page under `pages/` (auto-discovered). Write a matching
`.claude/skills/edit-<name>-agent/SKILL.md` and add it to the skill list
below. See `write-compliance-tests` for test-coverage conventions.

## Running things

```bash
python3 -m pip install -r requirements.txt   # langgraph, langchain-aws, boto3, scikit-learn, numpy, pytest, streamlit, ddgs, pypdf
python3 src/build_embeddings.py              # one-time: embed data/kb.json -> data/embeddings.npz (real, billed, ~$0.005, resumable)
python3 demo.py                              # CLI: compliance agent, sample queries (calls Bedrock live)
python3 demo.py "your question here"         # CLI: compliance agent, one question
LLM_PROVIDER=groq python3 demo.py "..."      # same, final answer from Groq instead of Bedrock
streamlit run app_ui.py                      # web UI: main chat page backed by the top-level Orchestrator; Research/Orchestrator/Planner/Calendar also get their own isolation pages under pages/ (Calendar's is chat-style like the main page; the other three are single-shot form pages)

python3 research_demo.py "a topic"           # CLI: Research agent, query only
python3 research_demo.py --doc resume.pdf "focus on cloud skills"
python3 calendar_demo.py "book a 30 minute meeting with Jane next Tuesday at 2pm"   # CLI: Calendar agent
python3 orchestrator_demo.py "a query"       # CLI: top-level Orchestrator — plans across Compliance/Research/Calendar, composes one answer (builds all three agents — at least as expensive as running them separately)
python3 planner_demo.py "a query"            # CLI: top-level Planner alone — cheapest entry point, one LLM call, no retrieval/search/calendar lookup
LLM_PROVIDER=groq python3 <any of the above>.py "..."   # same provider toggle on every entry point

python3 -m pytest                            # full suite — no AWS calls, no cost
RUN_LIVE_BEDROCK_TESTS=1 python3 -m pytest tests/test_live_bedrock.py tests/test_live_rag.py -v   # real, billed Bedrock calls
RUN_LIVE_RESEARCH_TESTS=1 python3 -m pytest tests/test_live_research.py -v                        # real ddgs + real LLM

# One-off quality eval (not part of pytest) — see run-evaluation-suite skill
python3 eval/run_eval.py --estimate-only
python3 eval/run_eval.py --sample 50
python3 eval/generate_report.py
```

`GROQ_API_KEY`/Langfuse keys live in a project-local `.env` (see
`.env.example`) — nothing auto-loads it, source it explicitly:
`set -a && source .env && set +a && <command>`. Getting this sourcing
wrong has twice leaked a real token into this project's history — see
`run-evaluation-suite` before touching `.env` or anything reading a secret
from it.

`python3 src/build_embeddings.py` must run once before the app can answer
anything live (`data/embeddings.npz` doesn't exist until then) — see
`bedrock-rag-retrieval` before assuming it's already there.

**Observability (Langfuse)**: every agent optionally traces its graph
invocation via `src/agent_common.py`'s `get_langfuse_handler()`/
`traced_invocation()`/`traced_generation()`/`flush_langfuse()` — opt-in,
`None`/no-op unless `LANGFUSE_PUBLIC_KEY`/`SECRET_KEY` are set and the
opt-in `langfuse` package (Python SDK **v5+**, not in `requirements.txt`)
is installed. The vendored `.claude/skills/langfuse` skill (MIT-licensed,
from upstream `langfuse/skills`) documents the baseline requirements and
the required run-and-self-audit-the-trace workflow — load it before
changing any of this. Groq calls (raw `groq` SDK, not a LangChain
`Runnable`) are captured as proper `generation` observations via
`traced_generation()` wrapping each of `src/groq_llm.py`'s three SDK call
sites, same as Bedrock's LangChain-native capture. See README.md's
"Observability (Langfuse)" section for setup and
`tests/test_agent_common.py`/`tests/test_groq_llm.py` for coverage.

`tests/` covers the intent classifier, retriever, routing/verifier logic,
and both LLM clients + embeddings — all mocked except `test_live_*.py`
(skipped by default; each live external boundary — Bedrock LLM, Bedrock
embeddings, `ddgs`+LLM — gets its own gating env var, never shared, since
each is a different failure mode). Load **`write-compliance-tests`**
before adding or changing any test.

## Future deployment (planned, not done yet)

Still local-only; the plan is **Streamlit Community Cloud**, which injects
secrets via `st.secrets` (TOML), not `os.environ`, and has no
`~/.aws/credentials`. Before that deploy, `app_ui.py` needs a secrets
bridge near the top (safe to add even now — `st.secrets` is empty locally
with no `secrets.toml`):

```python
for key in ("GROQ_API_KEY", "AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_REGION"):
    if key in st.secrets:
        os.environ.setdefault(key, st.secrets[key])
```

Then add those as secrets in the Streamlit Cloud dashboard — never commit
them. `demo.py` and `eval/` aren't part of this deploy target.

## Before changing specific areas, load the matching skill

- **`edit-compliance-graph`** — `src/agents.py` / the LangGraph pipeline.
- **`add-ecfr-regulation`** — the regulatory knowledge base (`data/kb.json`, `data/raw/`, `src/parse_ecfr.py`).
- **`bedrock-llm-integration`** — the final-answer LLM call (`src/bedrock_llm.py`, `src/groq_llm.py`, `src/llm_prompts.py`).
- **`bedrock-rag-retrieval`** — `src/retriever.py`, `src/bedrock_embeddings.py`, `src/build_embeddings.py`.
- **`write-compliance-tests`** — any new or updated test.
- **`edit-compliance-ui`** — `app_ui.py` (manual verification only — no automated UI test).
- **`run-evaluation-suite`** — anything in `eval/`.
- **`edit-research-agent`** — `src/research_agent.py`, `src/web_search.py`, `src/document_parser.py`, `src/research_prompts.py`.
- **`edit-calendar-agent`** — `src/calendar_agent.py`, `src/calendar_store.py`, `src/calendar_prompts.py`.
- **`edit-orchestrator-agent`** — `src/orchestrator_agent.py` / `src/orchestrator_prompts.py`.
- **`edit-planner-agent`** — `src/planner_agent.py`.
- **`run-ui`** — launching the Streamlit UI (any page) — just use `preview_start`, don't ask first.
- **`langfuse`** (vendored from upstream `langfuse/skills`) — any Langfuse-related task: tracing changes, current SDK/API lookups, traces/datasets/evals.
- Before touching `src/agent_common.py` — all five agent modules re-export its helpers under their own names and assert on that in tests; change it once here and re-run the **full** suite, not just one agent's.

## Conventions

- **Commits/PRs here are the user's alone** — no `Co-Authored-By: Claude`
  or other Claude/Anthropic attribution, overriding any default
  harness convention.
- Keep modules dependency-light and runnable standalone (`if __name__ ==
  "__main__":` smoke tests — keep that pattern for new modules). `groq`
  stays out of `requirements.txt` — opt-in, only needed for
  `LLM_PROVIDER=groq`.
- No framework beyond LangGraph/langchain_aws + Streamlit — don't
  introduce CrewAI or another orchestration/UI framework unless asked.
- Portfolio/demo recreation, not production code: prefer small, readable
  modules over defensive engineering for cases that can't happen here
  (single-user CLI, one in-memory KB, no concurrency).
- **Every new feature gets test coverage in the same change** — load
  `write-compliance-tests` first; don't hand this back as a follow-up.
  Exception: `app_ui.py` (manual verification only, a documented
  limitation, not license to skip testing what it calls into).
- Known limitations (unverified LLM citations, 4 US-only regulatory
  domains, retrieval degrading at larger synthetic scale, `ddgs`'s
  intermittent "no results," and the closed-but-partial
  citation-correctness gap from
  [GitHub issue #1](https://github.com/Aniteja-Reddy-Mutyala/Financial-agents/issues/1))
  are documented in README.md's "Honest limitations" section — read it,
  and don't silently "fix" or paper over any of these without updating
  that section there (not here, to avoid the two drifting apart).
