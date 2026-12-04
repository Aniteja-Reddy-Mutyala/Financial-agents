# Learnings, Hardest Problems, and the Road to Production

A guide for someone building a multi-agent system for the first time. It keeps
only the lessons that cost real time or would have caused real harm, each
stated once. Every number was measured and recorded in this repo.

---

## Part 1 — What this project is, in one paragraph

A LangGraph multi-agent system: 7 domain agents (Compliance/RAG, Research,
Calendar, Email, Case, Notification, Document) behind a top-level
**Orchestrator → Planner → Verifier** loop. The Planner splits a request into
subtasks and picks an agent for each, the Verifier checks the plan, the agents
run, and the Orchestrator composes one answer. The final-answer LLM is
model-agnostic (Bedrock or Groq), retrieval uses Titan embeddings, and
everything stateful is a local JSON-file simulation. **RAG** (retrieval-augmented
generation) means the system first retrieves regulation text, then asks the LLM
to answer from it.

---

## Part 2 — The learnings

### A. Put guarantees in code; prompts are only hints

An LLM is good at understanding language and bad at exact work. Ask it to
*extract*, then let code *compute, validate and enforce*.

| What happened | Fix | Lesson |
|---|---|---|
| "next Tuesday" resolved by the LLM to a Saturday, repeatably (Groq small model) | LLM extracts only the literal phrase; `resolve_date_phrase()` computes the date in code | Never ask an LLM to do date math, counting, or arithmetic. Extract, then compute. |
| Notification agent: model invented `severity="medium"` when the user never said one | Only trust a parsed severity if the request text states it | Treat every LLM-parsed field as untrusted input; validate against the source text. |
| Warning about a non-existent `case_id` was sometimes omitted by the model | Warning appended in code if the reply omits it | Anything that must appear in the output belongs in code, not in a prompt. |
| Calendar booked meetings in the past, and "5pm to 4pm" was booked anyway | Guards in `parse_request_node` (not in the past, end after start, missing fields) | Test date edge cases explicitly (past, year boundary, leap year, backwards ranges). |
| Planner left later subtasks as vague pronouns (~60% on Groq) | `dispatch_node` appends earlier subtasks as passive context | When a prompt fix is only partly reliable, add a deterministic backstop. |
| A hallucinated agent name could be dispatched | The plan is filtered against the registry of real agents | Filter LLM output against a whitelist. |
| "Close case 9999 and notify the CCO" said the case doesn't exist, then claimed it closed it | Agents that write check the precondition in code; on a definite "not found" they create nothing and reply with fixed text, no LLM call | A warning can be ignored by the model, so block writes in code. |

**Rule of thumb:** prompt → parse → *validate/repair in code*. The prompt is a suggestion; the code is the contract.

- **Warn for reads, block for writes.** Any action that changes state must be blocked in code when its precondition fails.
- Only a *definite* "no such case" blocks the write. A store outage must not be mistaken for "not found".

### B. LLM routing is non-deterministic, so measure it

- "Tell me about my meetings" went to *compliance* about 1 run in 6 or 7. One successful re-test proved nothing. A sharper agent description fixed it, and it was then re-measured at 8/8.
- Planner mistakes cluster on **confusable pairs**. Document lookups that named a topic ("find reviews about the HIPAA risk assessment") went to `research` instead of `document` (issue #18).
- **The method that worked:** freeze the test queries *before* changing the prompt, record the baseline, run every query 5 times, change one thing, re-run. Held-out routing went 89.8% → 95.7% (47 queries) and 89.1% → 100% (44 queries). (Verifier false-rejection counts of 9/211 → 6/225 and 0/220 were reported in a session but the run outputs were not saved, so they cannot be reproduced. The verified example is commit 1ae36ea: document-status false rejections 15/50 → 4/50, 0/49, 1/50.)
- The first fix was incomplete, and only the repeated runs showed it. A second, narrow rule helped but did not finish the job: on a fresh dev set it went 0/30 → 20/30, the 47 set reached 97.9%, and wrongly rejected plans rose 6 → 10 (probably noise, unverified). Two topic-heavy lookups still misroute (issue #22). A regex for "find ... reviews" was rejected because "find reviews of <product>" is legitimately research; a guard needs extra context such as a tracker keyword. Keep the queries you tuned on separate from the ones you judge on.
- A test that asserts prompt wording is a weak guard. It stops accidental edits, but the repeated-run eval is the real check.
- Multi-part requests made later subtasks vague ("send it to her"). When a prompt fix is only partly reliable, add a deterministic backstop: dispatch now appends the earlier subtasks as context.

### C. Every LLM hop is a lossy channel

- The planner prompt said to "rephrase to stand alone". The model lowercased and reworded the query, and only 4 of 82 single-agent queries came back verbatim.
- That changed the top-3 retrieved sections for 47% of them. For one subpoena question it dropped the right section in 3 of 10 plans, producing the wrong answer.
- **Fix:** a one-subtask plan forwards the user's original words. Don't pass a model's paraphrase to a component that could use the original.
- Measure how often an intermediate step changes the text *before* blaming retrieval.

### D. Fail-open vs fail-closed is a design decision

*Fail open* means continue when a safety check can't run. *Fail closed* means stop.

- A Verifier outage fails open, which is reasonable: don't block the pipeline.
- But the plan → verify → retry loop *also* failed open after its retry limit, so a Verifier that correctly rejected a nonsense plan couldn't stop a **billed embedding call** for "!!!" (issue #9).
- **Fix:** an explicit `none` route, and a safety net that separates "the Planner's output never parsed" (don't dispatch) from "the Verifier merely disagrees" (dispatch).
- A **Planner** LLM outage (for example a 429 rate limit) fell back to "route everything to compliance" with no signal, so calendar and email requests got regulation answers and the bug looked like a model misroute (issues #56, #57). The outage is now flagged separately from a garbled reply, and a small keyword router is used only during an outage (commit b41c9c1). Re-run any "misrouting" report with the provider healthy before tuning prompts.
- Ask for each guard: *what does failing open cost?* If the answer is money, data writes or a wrong compliance answer, fail closed.

### E. Plumbing bugs that look like model bugs

When behaviour "feels like the model", first check that the configuration actually reached the component.

- **Provider toggle silently ignored.** The Orchestrator's default domain agents didn't inherit its `llm`, so the UI's Bedrock/Groq switch did nothing for them. Only manual UI testing found it.
- **Import-time config.** Read `LLM_PROVIDER` on each call, not at import, or toggles don't work.
- **Nested exception tuples aren't flattened.** `except (A, B)` where `A` is itself a tuple raises `TypeError` only when an error actually happens. Test error paths, not only happy paths.
- **Default arguments bind once, at definition time.** Inject dependencies through the constructor so tests can fake them.
- **Never mutate LangGraph state.** Nodes return partial updates.
- **Streamlit caches imports.** Edits under `src/` don't take effect until the server restarts, so you can "verify" a fix against old code.

### F. Handle every failure on purpose

- **One boundary → one typed exception → one fallback → one test.** Every LLM, store, search and file call catches its failure modes and degrades to a static answer. `.handle()` never raises. A missed store `try/except` once let a raw `JSONDecodeError` escape.
- **Give each failure its own honest message.** "Search found nothing" and "search worked but the LLM failed to summarise" need different replies; showing raw results with no summary is more useful than "nothing found". Put the technical detail in logs and traces, not in the user's reply.
- **Retries need a bound, a log line and an exit.** Live retry: 3 attempts, exponential backoff with jitter, 10 s cap, then a typed `Unavailable`. A retry loop on a stuck provider is a cost and latency risk, not resilience. Keep it separate from the offline batch retry, which is tuned differently.
- **Adding a safety mechanism means re-checking every caller.** Retry exhaustion in the retriever would have crashed the UI until the caller was fixed.

### G. RAG: right citations do not mean a right answer

The most important quality finding of the project.

- The structural eval said 99.9% of citations were in the right domain. An LLM judge reading the actual answers found only **64.9%** substantively correct, with HIPAA at 30% and FDA at 46%.
- Root causes surfaced one layer at a time:
  1. Chunks cut mid-sentence lost the decisive clause, so chunking now respects sentences.
  2. Fixed padding on intent descriptions skewed FDA retrieval toward "signature" vocabulary (`NO_PAD_INTENTS`).
  3. The best chunk was clause (c) and the needed clause (b) sat next to it, so bounded neighbour-chunk expansion was added.
  4. The evidence was then present but the LLM still ignored it. The problem had moved from retrieval to generation.
- A first fix (full-section text plus a stricter prompt) fixed two hand-picked cases but made a 32-case before/after worse (40.6% → 37.5%). It was reverted.
- After the kept fixes: FDA 46% → 76.7%, HIPAA 30% → 78.9%.
- **A better retrieval metric can still make answers worse.** An opt-in LLM reranker raised recall@3 (held-out, n=20: 0.850 to 0.875 raw; 0.725 to 0.825 through the pipeline), but live answers on the issue-53 set fell from 70/75 to 59/75, because it pushed out a section the keyword patches had added. A hybrid keyword-plus-dense merge lost on both sets. Not merged (experiment commits 648e7dc, 175e69f, b016254; numbers are from the subagent's report, small sets). Judge a retrieval change on final answers, not only recall.
- Later findings:
  - **Size a penalty to the problem.** To stop a non-bank section (score 0.68) outranking the right one (0.44), a 0.06 demotion did nothing. It needed 0.3.
  - **Huge sections.** 164.512 is about 100 chunks, and the chunk shown wasn't the subpoena rule. Chunks had no section heading. Structure-aware chunking is being tried.
  - **Vocabulary gaps.** The corpus never says "ePHI". Expansion raised top similarity from 0.62 to 0.79 yet changed no held-out result.
  - **Stub sections** that only point elsewhere crowd out real ones, so they take a small penalty.
  - The citation footer lists only sections the answer used (3.05 → 1.66 per case), so the eval scores what was used.
- Chitchat handling: adding a "chitchat" class to the small classifier broke working queries, and a phrase list needed a patch for every new phrasing. An LLM-judged `escalate_node` with **no evidence to cite** replaced both, so hallucinated citations became structurally impossible. Prefer designs that prevent a failure over ones that prompt it away.

### H. Evaluation: how not to fool yourself

- **Mocked tests prove plumbing; real runs prove behaviour.** A 64-case end-to-end eval found five real bugs while 972 mocked tests passed. Four were in the Calendar and Document agents (a `KeyError`, a backwards time range, a list treated as availability, an invented title). The fifth was the "close case 9999" bug in A.
- **Use two kinds of check.** The "9999" bug slipped past the deterministic check because the answer contained "9999"; only the LLM judge caught it. Calibrate the judge too: it flagged read-only lookups as unfaithful because their store diff is empty by design.
- **Structural metrics hide wrong answers.** See G. You need an answer-level judge.
- **Control noise before trusting a delta.** Fix the seed, use `temperature=0`, keep the same judge, and filter to the intents you changed. Even so, a 5-case slice scored 60%, 80%, 60% across runs, and ±20 points is normal on 50 cases.
- **Keep a held-out set, chosen before you change code.** Ideas that were neutral on the 44-case held-out set (acronym expansion, `top_k=4`, a lexical rerank) were reverted.
  - A hand-written hint helper fixed eval cases but is tuned to them: subpoena answers named the right section in 17 of 25 runs with it and 4 of 25 without.
  - The classifier went from 80.3% to 99.79% only because the new training examples paraphrase the eval's own templates.
  - "Judge-correct 3% → 93%" on judge-flagged cases is a selection effect, because they were picked for being wrong.
  - A 2-case gain (88.6% → 93.2%) is within noise. Report it as neutral.
  - Templated datasets leak templates, so even a held-out set is not fully independent.
- **Practicalities.** Use separate suites for separate questions (answer quality vs routing). Pilot with a sample and estimate cost first. Checkpoint long runs. Check a CFR prefix, not one exact section, as ground truth. A filtered run once overwrote the full `results.json`, so back up before billed runs and checksum afterwards.
- **A null judge verdict has several causes** (quota error, empty output, unparsed text). Don't treat them as one failure.

### I. Test without spending money

- Always pass fake `agents=` in orchestrator tests. Building the real defaults creates a real Bedrock client, so a plumbing test would bill you.
- One live-test env var per external boundary (`RUN_LIVE_BEDROCK_TESTS`, `RUN_LIVE_RESEARCH_TESTS`, `RUN_LIVE_PLANNER_TESTS`), so a search outage and an LLM outage stay separable.
- `xfail(strict=True)` is for a real, root-caused bug you're deliberately not fixing yet. When fixed, convert it to a regression test and never delete it.
- One cross-roster robustness sweep checks that `.handle()` never raises for junk input or a downed dependency. It catches what per-agent tests miss.
- Every new feature ships with its tests in the same change.

### J. Provider quirks you only find by running live

- Groq `gpt-oss-20b` is a reasoning model: hidden reasoning used up to 271 of 310 tokens, giving empty or cut-off answers. Fixes: `reasoning_effort="low"`, a larger `max_tokens`, and treating empty output or `finish_reason="length"` as a provider failure.
- Groq has no embeddings API, so even "free Groq mode" makes a billed Bedrock call for retrieval.
- Daily token quotas killed a judge run midway. A second judge provider and pacing fixed it.
- Bedrock Titan embeddings throttle quickly: 10-way concurrency hit `ThrottlingException` immediately (see `bedrock-rag-retrieval`). The exact requests/minute quota is unverified, so eval scripts should pace calls, retry with backoff and save results incrementally.
- Model-agnostic is not model-identical. Keep one interface and one shared prompt, and treat each provider's failure modes separately.
- Langfuse missed Groq calls because the raw SDK bypasses the LangChain callback, so a `traced_generation()` wrapper was added.

### K. Working with Claude Code and parallel sessions

- **Skills are per-module memory.** Each `edit-*-agent` skill holds that module's regression history, so a later session doesn't repeat old bugs. Keep one source of truth per fact, because docs drift.
- **Confirm scope before building.** "Simulation or real integration?" was settled with the user before each agent. Memory persistence was deliberately not added as a side effect of a UI fix.
- **Reproduce first.** Reproduce a reported bug with repeated real calls before changing anything, and write the hypothesis down. Revert quickly when the numbers disagree.
- **State a scope and call cap when delegating.** One subagent ran about 825 billed calls before a "test only flagged cases" message arrived; another run used about 1,400 calls against "a few hundred". Both were under $1, but avoidable.
- **Verify which provider actually ran.** A UI test silently fell back to Groq, hit 429s and returned templates. Those runs were discarded.
- **Treat a subagent's report as a claim.** The caveats (in-distribution gains, unverified live paths) mattered more than the headline.
- **Several sessions in one folder mix their changes.** Commit each session's work separately and stage specific files.
- **A spawned test session shares your checkout unless you isolate it.** A child started without a worktree ignored "just confirm and stop" and committed and merged fix branches into the shared checkout (git shows the merges; a push to `origin` was reported but not confirmed). Give write-capable children a worktree and an explicit "do not commit or push".
- **Don't automate a browser pane the user is also using.** Clicks collided and made a toggle look broken. Billed toggles (Bedrock) should be flipped by the user, with the subagent only checking their state.
- **Secrets.** A real token leaked into git history twice from careless `.env` handling. Source `.env` explicitly and never bake it into commands.
- Document known limitations next to the numbers, as the README does. A UI chat history is not agent memory, and the docs say so.

### L. UI lessons

- Stale copy is a bug. Captions still said "Compliance/Research" after new agents were added, and "2 extra calls" when the loop could make about 7. Build captions from one roster function.
- Streamlit Cloud has no `~/.aws/credentials` and passes secrets via `st.secrets`, which raises when no `secrets.toml` exists. Bridge it in a `try/except`.
- Adding an agent touches three places (`orchestrator_agent.py`, `planner_agent.py`, `orchestrator_prompts.py`), so keep them in sync.
- "Defaults encode assumptions." `DEFAULT_AGENT="compliance"` exists because most users ask compliance questions. Know why before changing it.

---

## Part 3 — The hardest problems, ranked

| # | Problem | Why it was hard |
|---|---|---|
| 1 | **Semantically wrong answers behind correct citations** (issue #1) | Invisible to structural metrics; four stacked root causes; one fix reverted; the last one (LLM ignoring evidence) is still open. |
| 2 | **Non-deterministic planner routing** (incl. #12, #18) | Not reproducible on demand; every fix needs repeated runs; confusable pairs keep appearing. |
| 3 | **Fail-open loop causing billed dispatch** (#9) | The guard worked; the *policy around it* defeated it. A design flaw, not a code bug. |
| 4 | **Writes claimed but invalid** | Agents reported closing or notifying about a case that doesn't exist; only an end-to-end LLM judge caught it. |
| 5 | **Fixes that overfit the eval** | Hints and templated paraphrases raised in-distribution scores; only a pre-seeded held-out set showed the gains were neutral. |
| 6 | **Making the final LLM provider-agnostic** | Reasoning-token truncation, empty outputs, quotas, no embeddings API. |
| 7 | **Config not reaching sub-agents** | Silent; only manual UI testing showed it. |

---

## Part 4 — Production-readiness gap analysis

The project is honest *demo-scale*: strong on graceful degradation, tests and
measurement; weak on state, security, deployment and scale. There is no
`Dockerfile`, no `.github/`, no input-length cap and no checkpointer, and the
stores write plain JSON.

### P0 — Before any real user touches it

1. **Real persistence and atomic writes.** A crash mid-write corrupts a JSON store, and two sessions lose each other's updates. Move to SQLite or Postgres with transactions (at minimum write-temp-then-`os.replace` plus a lock), and keep the `StoreUnavailable` contract.
2. **Authentication, authorization and tenancy.** Today every user sees every case and email. Add SSO, scope rows by user or tenant, and role-gate sign-off and escalation.
3. **Input hardening and prompt injection.** Cap query size. Treat web text and uploaded PDFs as untrusted. Require human confirmation before any side-effecting action, and allow-list tools per agent.
4. **Secrets management.** Use a secrets manager and IAM roles instead of `.env`, plus secret scanning (gitleaks) in pre-commit and CI.
5. **CI/CD and pinned dependencies.** Run `pytest`, lint, type checks and a dependency audit on every PR, and pin versions (`requirements.txt` is all `>=`).
6. **Containerize and deploy properly.** Dockerfile, health check, non-root user. Streamlit Community Cloud suits a demo, not real compliance data.

### P1 — Reliability and trust

7. **Close the measured quality gap.** FDA and HIPAA answers are about 77–79% correct. HIPAA safeguards still cite the wrong sections, and subpoena case #1383, #990 and #53 are still wrong. Replace the hint file with structure-aware chunking judged on a held-out set. Consider a claim-vs-evidence check on the *final answer* (today the Verifier checks only the plan), hybrid BM25 plus dense retrieval with a reranker, or a stronger generation model.
8. **Run evals in CI as a gate.** A small seeded golden set (routing plus an answer-level judge) with thresholds and confidence intervals.
9. **Audit every fail-open path.** Make billed or side-effecting paths fail closed with a clear message.
10. **Rate limits, budgets and a circuit breaker.** Per-user quotas, a per-request cost cap, and a breaker for repeated provider failures. The retry helper retries but never opens a circuit.
11. **Metrics and alerts.** Add structured logs with request IDs and track latency p50/p95, fallback rate, escalation rate and plan-reject rate. Fallback rate is the best health signal.
12. **Tamper-evident audit log.** Append-only, signed records of who asked what, what evidence was retrieved and what action was taken, with retention and PII redaction.

### P2 — The "ecosystem" claim and scale

13. **Real memory.** A LangGraph checkpointer for conversation threads and long-term memory with explicit retention. This is the one resume-claimed feature still absent.
14. **Real integrations** behind the existing store interfaces (Graph or Gmail, a case system, a pager, a document system).
15. **Latency.** One request can take about 7 sequential LLM calls. Cache planner results, run independent subtasks in parallel, and stream the answer.
16. **Retrieval at scale.** Move from the in-memory NumPy index to a vector store with incremental re-indexing, and version the corpus so past answers can be reproduced.
17. **Compliance of the tool itself.** Data classification, model-risk documentation (intended use, limits, validation results), human sign-off for regulatory conclusions, and a not-legal-advice notice.
18. **Coverage the README admits is missing:** GDPR and SOC 2, non-US regimes, jurisdiction awareness.

### Suggested order of work

1. CI, lockfile and secret scanning (1 day; unblocks the rest).
2. SQLite-backed stores with atomic writes.
3. Input caps, confirm-before-side-effect, fail-closed audit.
4. Golden eval set wired into CI.
5. Auth, tenancy and containerized deploy.
6. Final-answer verifier and retrieval upgrades, driven by eval numbers.
7. Checkpointer-based memory.
8. Real integrations, one agent at a time.

---

## Part 5 — Habits worth keeping

- Measure before and after; revert fixes that don't generalize.
- One external boundary → one typed exception → one fallback → one test.
- Put guarantees in code, hints in prompts.
- Gate anything that costs money behind an explicit opt-in, and decide fail-open vs fail-closed for each guard.
- Confirm scope before building; don't add features as side effects.
