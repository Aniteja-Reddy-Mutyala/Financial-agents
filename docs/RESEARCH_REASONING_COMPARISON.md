# Research synthesis: reasoning effort A/B (Haiku 5.5)

Indicative only (n is small, no significance test). Raw per-call data: `eval/research_reasoning_results.json`; queries (fixed before running): `eval/research_reasoning_queries.py`; runner: `eval/run_research_reasoning.py`.
8 fresh topic queries x 2 reps per condition, real `ddgs` search, real Haiku 5.5. Prices used: $0.10 / $0.50 per M tokens (same as the other eval scripts).

| condition | calls | template fallback | stopped at max_tokens | mean answer chars | mean sources cited | mean in / out tokens | max out tokens | cost per query | mean latency | total |
|---|---|---|---|---|---|---|---|---|---|---|
| default (old request: adaptive thinking, max_tokens 1200) | 16 | 16 (100%) | 16 | 2814 (template text) | 4.4 (template) | 2146 / 1200 | 1200 | $0.0008 | 7.3 s | $0.013 |
| medium (new default: effort medium, max_tokens 4096) | 16 | 0 (0%) | 0 | 3573 | 3.9 | 1790 / 2282 | 3894 | $0.0013 | 11.5 s | $0.021 |
| off (thinking disabled, max_tokens 1200), valid calls only | 8 of 16 | 6 of 8 | 6 | n/a | n/a | n/a | 1200 | $0.0003 | n/a | $0.006 |

Notes
- The `off` rep 0 batch is void: `ddgs` returned no results for all 8 queries (the known intermittent "no results"), so no LLM synthesis ran. Only rep 1 (8 queries) counts, and 6 of those 8 still truncated at 1200 tokens with thinking off. So thinking is not the only cause: the research report itself is long, and 1200 tokens is too small. The larger budget is what fixes it.
- Answer length and "sources cited" for the default condition describe the raw template fallback, not a model answer.
- Medium had no fallback and no truncation on 16 of 16, but the largest output was 3894 of 4096 tokens, so the margin is thin. A longer topic could still truncate (it would degrade to the template, as before). Raising `REASONING_MAX_TOKENS` is the lever if that shows up.
- Cost: medium is about 1.6x the default per query, but the default's cost buys only the fallback.

## Orchestrator end-to-end re-run (LLM_PROVIDER=anthropic, temp stores, 19 queries)
Output: `eval/orchestrator_e2e_rerun_results.md`.
- Wiring: planner is now `AnthropicSummarizer(claude-haiku-5-5, effort=off)`; wiring problems: none (the previous run flagged the planner).
- 19 of 19 queries as expected on plan and store effects, no exceptions, 0 plan retries.
- New check (trace lines with "template fallback" / "LLM unavailable"): none in any query. Composer (queries 14, 15, 16), email (3, 4, 15), document (9, 10, 16) and research (13) all produced model answers. Query 13 used to fall back to the raw template and now returns a model-written report (10.0 s).
- Haiku spend for this run: $0.021. A first attempt was started without `LLM_PROVIDER=anthropic` (so everything ran on Nova Micro) and was killed at query 10; it spent only Nova Micro tokens and one Haiku planner call per query, and is not reported.

## Recommendation
Keep the change (medium by default, 4096 budget). Baseline fell back to the template on 16 of 16 queries; medium on 0 of 16.
Total spend for this step about $0.06 (A/B $0.040 including the void off batch, e2e $0.021, plus a few cents Nova Micro/Titan not metered).
