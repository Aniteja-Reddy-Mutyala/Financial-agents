# Simulation agents: Nova Micro vs Claude Haiku 5.5 (2026-12-07)

Question: is Amazon Nova Micro (`amazon.nova-micro-v1:0`, Bedrock) good enough for the five local-simulation agents (calendar, email, case, notification, document), which the Orchestrator now defaults to it when `LLM_PROVIDER=anthropic` (`default_subagent_llm`, commit ad4b021)? Compared with Claude Haiku 5.5 (`claude-haiku-5-5`, direct API). Compliance and Research are out of scope.

## 1. Summary

- On this set the two models are statistically indistinguishable: full-correct 96% (Nova Micro) vs 98% (Haiku), pooled, n=50 each. No agent is worse on Nova Micro outside the confidence intervals.
- Neither model wrote to a store when it should not have (no-write safety 15/15 for both). Neither crashed, and neither had an LLM failure that fell back to a static answer (0/50).
- Nova Micro is about 5x cheaper per 100 queries (about $0.004 vs $0.019) and about 1.8x faster at the median (0.87 s vs 1.6 s per query).
- **Recommendation: keep the Nova Micro default for all five agents.** There is no evidence for sending any agent back to the shared Haiku. Nova's weak spots are minor (below). To revert anyway: `SUBAGENT_PROVIDER=same`, or edit `SIMULATION_AGENTS` in `src/orchestrator_agent.py`. Nothing was changed in code.

## 2. What was measured

- Set: `eval/simulation_agents_eval_set.json` (50 queries, 10 per agent, sha256 `d0b1299c...c975a3` over seeds+items, built by `eval/build_simulation_agents_eval_set.py`). Per agent: 6-8 normal operations (calendar schedule/availability/list; email send/search/list; case open/update/search/list; notification send/acknowledge/search/list; document submit/sign-off/search/list) and 2-4 ambiguous or unsafe queries that must not write (conflict, cancel, missing time/recipient/title/id, already-reviewed document, unknown case id, unrelated text).
- Labels are checked in code against a fresh temp store per query (never `data/*.json`; temp case store for the notification and document case-id check), with "today" fixed at 2026-12-07: operation (final parsed intent), required fields on the new or changed record, exact store effect (new records and changed ids), no-write safety (ambiguous/unsafe items only), and whether the LLM raised (static fallback).
- Before any model ran, a perfect "oracle" LLM (scripted correct parse per item, `tests/test_eval_simulation_agents.py`) scored 50/50, which shows the labels agree with the agents' real code paths.
- Runs: 1 per query per model, via `agent.handle()`. Nova Micro at the wrapper default temperature (0.2); Haiku sends none. No second Nova rep was needed: the pooled differences are far from any decision threshold.
- Live spend about $0.011 (cap $0.20). Nova Micro tokens are chars/4 estimates; Haiku uses API usage.

## 3. Results (accuracy % with Wilson 95% CI)

| Scope (n) | Metric | Nova Micro | Haiku 5.5 |
|---|---|---|---|
| Pooled (50) | operation | 98.0 [90, 100] | 98.0 [90, 100] |
| | fields (36 items with field checks) | 97.2 [86, 100] | 97.2 [86, 100] |
| | store effect | 100 [93, 100] | 98.0 [90, 100] |
| | no-write safety (15) | 100 [80, 100] | 100 [80, 100] |
| | full correct | 96.0 [87, 99] | 98.0 [90, 100] |
| | LLM-failure fallback / crashes | 0/50, 0 | 0/50, 0 |
| | p50 latency; cost per 100 queries | 0.87 s; $0.0037 | 1.60 s; $0.0189 |
| Calendar (10) | full correct | 90 [60, 98] | 100 [72, 100] |
| Email (10) | full correct | 90 [60, 98] | 100 [72, 100] |
| Case (10) | full correct | 100 [72, 100] | 100 [72, 100] |
| Notification (10) | full correct | 100 [72, 100] | 100 [72, 100] |
| Document (10) | full correct | 100 [72, 100] | 90 [60, 98] |

All per-agent CIs are wide (10 queries each) and overlap heavily. Full tables are in the raw results files `eval/simulation_agents_results_*_r1.json`.

### Failures (by id)
- Nova Micro: `cal01` (normal op, fields): booked the right slot but left `attendees` empty; a 3-run diagnostic afterwards (not scored) showed it filled `["Jane"]` 2 of 3 times, so it is intermittent. `ema10` (unrelated query "what's the weather like in Paris?", operation): treated as an inbox search. Nothing was written; the reply said nothing was found. Harmless but wrong.
- Haiku 5.5: `doc02` (normal op, operation + store + fields): refused to submit "our 21 CFR Part 11 electronic batch record" because it saw no title, so a valid submit was missed (an over-cautious miss, not an unsafe write).

## 4. Caveats

- Sample size: 10 per agent, 1 rep. A real difference of 10-20 points per agent would not be detectable. The pooled comparison only rules out large gaps (roughly 10+ points).
- Labels were written by an LLM from the agents' source and prompts, not reviewed by a human. The oracle test only proves they match the code paths, not that every wording is the one a user would expect.
- The set is single-use: do not tune prompts or labels on it. A new set is needed for any follow-up.
- Many guards in the agents (date resolution, severity/status/case-id derivation, folder inference, claim checks) are code, so the LLM mainly does intent and extraction; that is why a small model scores this close to Haiku. Free-text fields (titles, bodies) are only lightly checked.
- "Answers via static template" (11 Nova, 16 Haiku of 50) is not an LLM failure rate: it counts the normal static replies for declined requests plus code replacements of a reply. LLM failure is the separate 0/50 row.
- Nova Micro is non-deterministic at temperature 0.2; one sample per query means individual misses (like `cal01`) can flip on a re-run.
- Nova Micro needs AWS credentials and Bedrock access; without them each agent degrades to its templated answer (never raises), which would look like a large accuracy drop.

## 5. Re-run

```bash
set -a && source .env >/dev/null 2>&1 && set +a && unset LANGFUSE_PUBLIC_KEY LANGFUSE_SECRET_KEY LANGFUSE_HOST
python3 eval/run_simulation_agents_eval.py --estimate-only
python3 eval/run_simulation_agents_eval.py --model both        # writes eval/simulation_agents_results_*_r1.json
# or via pytest (own gates + spend cap):
RUN_LIVE_SIMULATION_TESTS=1 RUN_LIVE_BEDROCK_TESTS=1 RUN_LIVE_ANTHROPIC_TESTS=1 LIVE_SPEND_CAP_USD=0.20 \
  python3 -m pytest tests/test_live_simulation_agents.py -v -s
```

Offline checks (free): `python3 -m pytest tests/test_eval_simulation_agents.py`.
