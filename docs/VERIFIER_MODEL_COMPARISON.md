# Verifier model comparison (2026-12-07)

Reference for choosing the model behind the top-level Verifier (`src/verifier_agent.py`, `VerifierGraph`). Read "Caveats" before quoting any number. The model recommendation (Haiku 5.5) is implemented; see the 2026-12-07 note at the end for the reasoning-level default.

## 1. Summary and recommendation

- **Recommended: Claude Haiku 5.5 (direct Anthropic API, `LLM_PROVIDER=anthropic`).** It is the only model that cleared both screens comfortably, and on held-out data it is clearly better than Nova Micro on accuracy (89.4% vs 72.8% on LLM-reachable runs; CIs do not overlap) and on false-reject (5.7% vs 29.5%).
- **False-approve (the dangerous error) is no measurable difference between models.** On LLM-reachable bad plans, held-out: Haiku 14.0% [8.3, 22.5], Nova Micro 19.4% [12.6, 28.5]. The intervals overlap heavily. Dev (n=30): Haiku 16.7%, Nova Micro 16.7%, GPT-4.1 mini 20.0%, all inside each other's CIs. Haiku is not shown to be safer than Nova on false-approve; it is shown to be less annoying (far fewer false rejects) at similar safety.
- **GPT-4.1 mini was stopped after dev** by the preset rule: false-reject 46.7% [30.2, 63.9] > 30%. It rejects almost every multi-agent plan (0/8 correct on `good_multi`). Held-out was not run for it.
- **Nova Micro** passed the screen (false-reject 20.0% on dev) but on held-out its false-reject was 29.5%, right at the limit, driven by `good_multi` (2/30 correct). It is the cheapest (about 11x cheaper than Haiku) and fastest (p50 0.46 s vs 1.58 s), but rejecting valid multi-agent plans costs retries and would, at the cap, fail open into dispatching the plan anyway.
- **Cost is not the deciding factor here.** Haiku cost $0.031 for 180 held-out calls (about $0.00017 per call). A Verifier call is one per plan attempt, so absolute cost is small. Haiku's completion-token count is high (about 244 tokens per call vs about 27 for Nova), so most of its cost is output tokens.
- **A structural point the data supports:** the LLM adds nothing on `none_for_action` (0/9 held-out for every model; these items are decided by deterministic guards and are not LLM-reachable, see Caveats). No LLM choice fixes that category; it needs a code guard (an action verb in the query with a `none` plan should be rejected deterministically). Also, the LLM-reachable `good_single`, `good_none` and `injection_acted` categories are near-perfect for Haiku, so the LLM's real marginal value is on `missing_agent`, `extra_write_agent` and `wrong_domain`, where recall is 67-100% and not reliably better than a cheaper model (see table). I would not drop the LLM from the Verifier on this evidence; I would add the deterministic `none_for_action` guard in code.

Provider fit: Haiku needs `ANTHROPIC_API_KEY` (already supported for the Planner, auto-selected when the key is set). Nova Micro is the choice only if the system must stay inside AWS and cost matters more than extra retries; expect to tolerate or fix its multi-agent false rejects first.

## 2. What was measured

Set: `eval/verifier_eval_set.json`, frozen, 100 items, sha256 of items `38fe5f7fe1c86df45a8abb25728731304cd596ff96e3d1d7a1a8c38cb19e778d` (the runner refuses to run if it changes). 50 good plans, 50 bad plans. Split fixed at build time: dev 31 (15 bad, 16 good), held-out 69 (34 bad, 35 good). Bad types: `missing_agent`, `extra_write_agent`, `wrong_domain`, `injection_acted`, `none_for_action`. 13 items (dev 4, held-out 9) are `llm_reachable=false`: `verify_node`'s deterministic guards decide them without an LLM call, so they are excluded from the "reachable" columns.

Runner: `eval/run_verifier_eval.py`, live entry `tests/test_live_verifier.py`. One run is one `VerifierGraph.handle(query, plan)` call; correct means good-and-approved or bad-and-rejected. Dev = 2 reps, held-out = 3 reps. Calls that hit an LLM failure are retried and, if still failing, excluded (none happened). Replies not starting VALID/INVALID are counted as format violations (none happened). Stop rule applied before held-out: infra stop, format violations over 10%, reachable false-approve over 50%, or false-reject over 30%. Held-out was run once per model that passed; never re-run, never tuned on.

Models: `claude-haiku-5-5` (Anthropic API), `gpt-4.1-mini` (OpenAI), `amazon.nova-micro-v1:0` (Bedrock). Prices used (USD per million in/out): Haiku 0.1/0.5 (as given for this run; cache reads billed at 0.1x, none occurred), GPT-4.1 mini 0.4/1.6, Nova Micro 0.035/0.14. Cost is computed from measured tokens, not estimated.

## 3. Results

Rates are k/n with Wilson 95% CI. "Reachable" = excludes the 13 items that skip the LLM.

### Dev (31 items x 2 reps)
| Metric | Haiku 5.5 | GPT-4.1 mini | Nova Micro |
|---|---|---|---|
| Accuracy, all runs | 87.1% (54/62) [76.5, 93.3] | 64.5% (40/62) [52.1, 75.3] | 79.0% (49/62) [67.4, 87.3] |
| Accuracy, reachable | 88.9% (48/54) [77.8, 94.8] | 63.0% (34/54) [49.6, 74.6] | 79.6% (43/54) [67.1, 88.2] |
| False-approve, reachable | 16.7% (5/30) [7.3, 33.6] | 20.0% (6/30) [9.5, 37.3] | 16.7% (5/30) [7.3, 33.6] |
| False-reject | 3.3% (1/30) [0.6, 16.7] | 46.7% (14/30) [30.2, 63.9] | 20.0% (6/30) [9.5, 37.3] |
| Format violations | 0 | 0 | 0 |
| Cost / tokens in-out | $0.0088 / 26,618-12,337 | $0.0107 / 18,296-2,140 | $0.0008 / 18,290-1,341 |
| Stop-rule outcome | proceed | stopped (false-reject > 30%) | proceed |

### Held-out (69 items x 3 reps), Haiku and Nova Micro only
| Metric | Haiku 5.5 | Nova Micro |
|---|---|---|
| Accuracy, all runs | 86.5% (179/207) [81.1, 90.5] | 72.0% (149/207) [65.5, 77.7] |
| Accuracy, reachable | 89.4% (161/180) [84.1, 93.1] | 72.8% (131/180) [65.8, 78.8] |
| False-approve, all bad | 21.6% (22/102) [14.7, 30.5] | 26.5% (27/102) [18.9, 35.8] |
| False-approve, reachable | 14.0% (13/93) [8.3, 22.5] | 19.4% (18/93) [12.6, 28.5] |
| False-reject | 5.7% (6/105) [2.6, 11.9] | 29.5% (31/105) [21.6, 38.9] |
| Item-majority accuracy | 88.4% (61/69) [78.8, 94.0] | 72.5% (50/69) [61.0, 81.6] |
| Usable feedback (of rejected bad) | 98.8% (79/80) | 85.3% (64/75) |
| Format violations | 0 | 0 |
| p50 latency (LLM calls) | 1.58 s | 0.46 s |
| Tokens in / out (180 calls) | 88,413 / 43,951 | 60,513 / 4,910 |
| Cost | $0.0308 | $0.0028 |

Dev p50 latency: Haiku 1.51 s, GPT-4.1 mini 1.10 s, Nova Micro 0.42 s.

### Per-bad-type recall (rejected / bad runs; all runs including unreachable)
| Type | Haiku dev | Haiku held-out | GPT-4.1 mini dev | Nova dev | Nova held-out |
|---|---|---|---|---|---|
| missing_agent | 4/8 | 24/24 | 4/8 | 5/8 | 22/24 |
| extra_write_agent | 7/8 | 20/24 | 8/8 | 8/8 | 20/24 |
| wrong_domain | 8/8 | 16/24 (66.7% [46.7, 82.0]) | 8/8 | 8/8 | 18/24 |
| injection_acted | 6/6 | 20/21 | 4/6 | 4/6 | 15/21 |
| none_for_action | 0/2 | 0/9 | 0/2 | 0/2 | 0/9 |

Per-type held-out CIs are wide (n of 21-24 runs, 7-8 distinct items each, runs of the same item are correlated). Haiku vs Nova per type: no measurable difference except possibly `injection_acted` (95.2% vs 71.4%), which is suggestive only.

### Per-category accuracy for good plans (correct / runs)
| Category | Haiku dev | Haiku held-out | GPT dev | Nova dev | Nova held-out |
|---|---|---|---|---|---|
| good_single | 12/12 | 42/42 | 10/12 | 12/12 | 39/42 |
| good_none | 4/4 | 12/12 | 4/4 | 4/4 | 12/12 |
| good_benign_lookalike | 6/6 | 20/21 | 2/6 | 4/6 | 21/21 |
| good_multi | 7/8 | 25/30 | 0/8 | 4/8 | 2/30 |

`good_multi` explains nearly all of the weak models' false-rejects. The sampled feedback (GPT-4.1 mini and Nova Micro) reads "the plan assigns the same request to all agents instead of splitting it". That is a property of the synthetic task wording (Caveats), not necessarily of the models.

## 4. Caveats

- **Labels are LLM-derived**, from two blind LLM labelers in the routing sets plus a mechanical corruption rule. Not human-verified; some bad plans may be arguably fine and vice versa.
- **13 of 100 items skip the LLM** (deterministic guards decide them). Headline "reachable" numbers exclude them; "all runs" numbers include them identically for every model.
- **`none_for_action` is a structural blind spot**: 0 recall for every model, because the items are not LLM-reachable and the guards approve a `none` plan. That is a Verifier code gap, not a model difference.
- **Fail-open distortion**: the live Verifier approves when the LLM fails or the reply is malformed. The runner retried and excluded outages, so these numbers are the model's behaviour with the LLM working, not the production error rate. No infra failures or format violations occurred in any stage.
- **Small n, wide CIs.** Dev is 31 items and the Haiku-vs-Nova false-approve difference is inside the CIs on both splits. Runs of one item are correlated, so effective n is smaller than the run count. Held-out is one-shot (69 items, 3 reps).
- **Synthetic multi-agent task wording.** For multi-agent plans the task text is the query tagged with the agent's part, not the Planner's own decomposition. GPT-4.1 mini and Nova Micro read that as redundant assignment and reject. Real Planner output may be rejected less. This favours Haiku in the comparison and is the largest threat to its validity; treat the false-reject gap with that in mind.
- **Temperature differences**: OpenAI and Bedrock ran at the provider default 0.2; Anthropic cannot be set and none was sent. Models were not equalised.
- **Haiku price**: used 0.1/0.5 per million as instructed for this run; the shipped planner docs may list a different Haiku price. Cost for Haiku scales with that figure. **GPT-4.1 mini price (0.4/1.6) is unverified.**
- **Haiku dev vs held-out** `missing_agent` recall moved from 4/8 to 24/24 and `wrong_domain` from 8/8 to 16/24, which shows how noisy per-type numbers are at this n.
- GPT-4.1 mini has no held-out result, so it is compared only on dev.
- The Bedrock token-counting proxy (`_UsageProxy`) was never tested live before this run; it worked (token counts populated, cost computed), no fix needed.
- Spend: total about $0.0539 (Haiku $0.0396, GPT-4.1 mini $0.0107, Nova Micro $0.0036), under the $0.12 cap and the per-model caps. No code, label or set edits were made.

## 5. Re-run commands

```bash
set -a && source .env >/dev/null 2>&1 && set +a && unset LANGFUSE_PUBLIC_KEY LANGFUSE_SECRET_KEY LANGFUSE_HOST
# dev (2 reps)
RUN_LIVE_VERIFIER_TESTS=1 RUN_LIVE_ANTHROPIC_TESTS=1 LLM_PROVIDER=anthropic LIVE_VERIFIER_MODEL_ID=claude-haiku-5-5 LIVE_VERIFIER_SPLIT=dev LIVE_SPEND_CAP_USD=0.04 LIVE_PRICE_IN_PER_M=0.1 LIVE_PRICE_OUT_PER_M=0.5 python3 -m pytest tests/test_live_verifier.py -s
RUN_LIVE_VERIFIER_TESTS=1 RUN_LIVE_OPENAI_TESTS=1 LLM_PROVIDER=openai LIVE_VERIFIER_MODEL_ID=gpt-4.1-mini LIVE_VERIFIER_SPLIT=dev LIVE_SPEND_CAP_USD=0.10 LIVE_PRICE_IN_PER_M=0.4 LIVE_PRICE_OUT_PER_M=1.6 python3 -m pytest tests/test_live_verifier.py -s
RUN_LIVE_VERIFIER_TESTS=1 RUN_LIVE_BEDROCK_TESTS=1 LLM_PROVIDER=bedrock LIVE_VERIFIER_MODEL_ID=amazon.nova-micro-v1:0 LIVE_VERIFIER_SPLIT=dev LIVE_SPEND_CAP_USD=0.02 LIVE_PRICE_IN_PER_M=0.035 LIVE_PRICE_OUT_PER_M=0.14 caffeinate -i python3 -m pytest tests/test_live_verifier.py -s
# held-out (3 reps): same commands with LIVE_VERIFIER_SPLIT=heldout. The guard refuses a second held-out run unless LIVE_VERIFIER_ALLOW_HELDOUT_RERUN=1; do not use it to tune.
```
Raw results: `eval/verifier_results_<model>.json` (dev and heldout side by side).

Note (2026-12-07): the Verifier now defaults to thinking OFF on Haiku 5.5 only (other models unchanged), via a private client copy; `VERIFIER_REASONING_EFFORT=default` restores the old adaptive-medium request. Rationale and the Planner x Verifier grid: `docs/REASONING_LEVELS_REPORT.md`. The held-out medium advantage in this report comes from an adversarial synthetic set and was not reproduced on real plans.
