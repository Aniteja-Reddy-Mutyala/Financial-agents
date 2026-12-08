# Haiku 5.5 reasoning levels for the Planner and Verifier (2026-12-07)

Measured with Claude Haiku 5.5 (direct Anthropic API). Companion to `ROUTING_MODEL_COMPARISON.md` (which model routes) and `VERIFIER_MODEL_COMPARISON.md` (which model verifies). Read "Caveats" before quoting any number.

## 1. Decision

| Agent | Setting | Why |
|---|---|---|
| Planner | **thinking off** (Haiku 5.5 only) | Same accuracy as low/medium, fastest, cheapest. |
| Verifier | **thinking off** (Haiku 5.5 only) | No accuracy difference on realistic plans; medium costs 35-60% more per correct plan and adds ~1 s at p90. |

- Both defaults apply **only to `claude-haiku-5-5`**, the only model measured. Any other model keeps the old request unchanged.
- Escape hatches: `PLANNER_REASONING_EFFORT` / `VERIFIER_REASONING_EFFORT` = `off|low|medium|high|default`. `default` sends no thinking parameter, which is the old behaviour (Haiku's adaptive thinking at medium effort).
- Switch the Verifier back to `default` (medium) if production logs show many good plans being rejected and retried. The only evidence for medium is the adversarial held-out set (section 4), which is synthetic.
- High was not tested: the trend was flat from off to medium, so there was no case for paying for it.

## 2. How Haiku 5.5 exposes reasoning

- No token budget (`thinking: {type: "enabled", budget_tokens}` returns 400). Reasoning is adaptive thinking only, **on by default at medium effort**.
- Depth control: `output_config: {effort: "low"|"medium"|"high"}`. Off: `thinking: {type: "disabled"}`.
- No temperature is sent. Thinking tokens are billed as output ($0.10 in / $0.50 out per million tokens, verified).
- **Important:** the wrapper used to send no thinking parameter, so every earlier "default" Haiku result in these reports was already measured at **medium**, not off.

## 3. Planner (120 queries, `eval/routing_fresh_sample120.json`, 1 rep, Wilson 95% CIs)

| Level | Accuracy | p50 / p90 latency | Output tokens per call | Cost per correct |
|---|---|---|---|---|
| Off | 92.5% [86.4, 96.0] | 0.60 / 0.81 s | 46 | $0.000063 |
| Low | 93.3% [87.4, 96.6] | 0.64 / 1.10 s | 70 | $0.000075 |
| Medium (old default, reused) | 91.9% [88.7, 94.3] | 0.77 / 1.96 s | 118 | $0.000098 |

- All accuracy differences are inside the intervals. Low produced thinking on only 11 of 120 calls: routing is short-label classification and gives thinking little to do.
- Same-code recheck (off vs old default, 120 queries): 111/120 vs 110/120, disagreeing on 3 queries (f039, f130, g017); p90 0.82 s vs 1.81 s; thinking blocks 0 vs 40; cost per correct $0.000058 vs $0.000095.

## 4. Verifier, held-out split of `eval/verifier_eval_set.json` (60 LLM-reachable runs per fresh level)

| Level | Accuracy | False-approve | False-reject | p50 / p90 | Cost per correct |
|---|---|---|---|---|---|
| Off | 85.0% [73.9, 91.9] | 9.7% | 17.1% | 0.85 / 1.11 s | $0.000098 |
| Low | 86.7% [75.8, 93.1] | 9.7% | 14.3% | 0.97 / 1.74 s | $0.000117 |
| Medium (reused, 3 reps) | 89.4% [84.1, 93.1] | 14.0% | 5.7% | 1.58 / 2.86 s | $0.000193 |

Accuracy and false-approve differences are inside the intervals. False-reject is the one visible pattern (off 17.1% vs medium 5.7%, intervals only just touch). This set is **adversarial**: half of its plans are synthetic bad plans, and multi-agent task wording is synthetic. The held-out set has now been run twice per model (a new condition each time, never tuned on).

## 5. Planner x Verifier grid (the real pipeline), 120 queries, 1 rep

Each of the 9 combinations runs the real Orchestrator loop (`route_after_verify` / `route_after_give_up` with real `PlannerGraph` and `VerifierGraph`): plan, verify, on rejection re-plan with the Verifier's feedback and re-verify at the same level, up to `MAX_PLAN_RETRIES` = 2, then dispatch the last plan anyway (fail open) or clarify. A clarify outcome counts as correct only for a correct none plan. Plans were generated fresh on current code (273 distinct plans judged at each Verifier level).

| Planner / Verifier | Final correct [95% CI] | p50 / p90 end-to-end | Retries (queries retried) | Cost per correct |
|---|---|---|---|---|
| off / off | 90.8% [84.3, 94.8] | 1.12 / 1.49 s | 10 (8) | $0.000125 |
| off / low | 91.7% [85.3, 95.4] | 1.11 / 1.68 s | 13 (9) | $0.000135 |
| off / medium | 90.0% [83.3, 94.2] | 1.10 / 2.29 s | 12 (9) | $0.000170 |
| low / off | 93.3% [87.4, 96.6] | 1.13 / 1.62 s | 5 (4) | $0.000128 |
| low / low | 93.3% [87.4, 96.6] | 1.14 / 1.84 s | 10 (7) | $0.000154 |
| low / medium | 91.7% [85.3, 95.4] | 1.17 / 2.66 s | 5 (4) | $0.000163 |
| medium / off | 91.7% [85.3, 95.4] | 1.20 / 2.56 s | 10 (6) | $0.000174 |
| medium / low | 91.7% [85.3, 95.4] | 1.22 / 3.18 s | 12 (9) | $0.000186 |
| medium / medium | 90.0% [83.3, 94.2] | 1.26 / 3.13 s | 7 (5) | $0.000198 |

- **No combination is statistically distinguishable.** Final correct spans 90.0-93.3%; all intervals overlap almost completely. Paired exact sign tests against off/medium: best p = 0.22 (low/off and low/low: 5 better, 1 worse), all others p >= 0.5. One rep of 120 queries cannot resolve gaps under about 8 points.
- Only 4-9 of 120 plans are rejected per combination, so the Verifier gate changes little. Medium did not help on realistic plans (medium/medium had the lowest Verifier accuracy, 91.7%).
- **Cost and latency do differ for real** (they are measured sums, not noisy estimates): cost per correct rises 35-60% from off to medium, and a medium Verifier adds about 1 s at p90.
- The Planner picking "low" (93.3%) is a 1.6-point gap, inside noise, so it is not worth the extra cost.
- False-approve cannot be read from the grid: each Planner level has only 8-11 bad plans.

## 6. Why this does not contradict section 4

Section 4 uses an adversarial set (synthetic bad plans) where medium rejects good plans least. Section 5 uses real plans, which are mostly good, so false-reject was 0.9-2.8% at every level. Real traffic looks like section 5. A false-reject costs one bounded retry (about 1-2 s and $0.0002), whereas a false-approve dispatches a bad plan, and off had the lower false-approve on the held-out set (9.7% vs 14.0%, not significant).

## 7. Caveats

- All labels are LLM-made (two blind labelers of the same family), not human-verified. The Verifier eval set's bad plans come from a mechanical corruption rule on top of those labels.
- 1 rep on 120 queries: differences under about 8 points are not detectable. More reps of the same queries would not change that.
- The Planner `medium` column is the earlier committed Haiku run; the same-code recheck (section 3) agrees with it. Off/low Planner numbers in the table were run before commit 0d517ad; the grid and same-code recheck were rerun on current code.
- The grid dispatches nothing: "final correct" means the final plan's agent set is an accepted set.
- Off was measured only on Haiku 5.5. It has not been measured on other models, and `thinking: disabled` is never sent to them.
- Verifier "none plan for a real action" is handled by a separate code guard (`none_plan_action_cue`, commit ea6fbfb), not by any reasoning level.

## 8. Cost of this study

About $0.12 in total: Planner levels $0.017, grid $0.082 (plans $0.025, judging $0.048, one-retry replay $0.010), real-loop retries $0.018 (the first Verifier-level runs were about $0.027). High was not run (estimated $0.03-0.27 depending on how much adaptive thinking it used).

## 9. How to re-run

```bash
set -a && source .env && set +a        # never print .env
unset LANGFUSE_PUBLIC_KEY LANGFUSE_SECRET_KEY LANGFUSE_HOST
# Planner at a level (off|low|medium|high|default), 1 rep:
PLANNER_REASONING_EFFORT=off RUN_LIVE_PLANNER_TESTS=1 RUN_LIVE_ANTHROPIC_TESTS=1 LLM_PROVIDER=anthropic \
  LIVE_PLANNER_MODEL_ID=claude-haiku-5-5 LIVE_ROUTING_REPS=1 LIVE_RUN_TAG=eff_off LIVE_SPEND_CAP_USD=0.06 \
  LIVE_PRICE_IN_PER_M=0.1 LIVE_PRICE_OUT_PER_M=0.5 python3 -m pytest tests/test_live_planner_sample.py -s
# Grid runner and cached plans/analysis: eval/run_reasoning_grid.py, eval/reasoning_grid_cache.json, eval/reasoning_grid_analysis.json
```

Raw per-level tables and the grid write-up are in the shared notes folder (`reasoning_levels_results.md`, `reasoning_grid_results.md`). Re-test on any change to the Planner or Verifier prompt, on a model version change, and when production logs show Verifier false-rejects.

## 10. Compliance answer call: thinking tokens truncated answers (2026-12-07)

**Problem.** In a UI test (issue #62) the compliance answer call on Haiku 5.5 often ended with `stop_reason=max_tokens` and fell back to the template answer. Cause: the wrapper sends no thinking parameter, so Haiku runs adaptive thinking at medium, thinking tokens count against `max_tokens`, and `MAX_TOKENS` is 1200 unless an explicit level is set (an explicit `off` does NOT raise it; only low/medium/high do, to 4096).

**Measurement** (12 queries: 6 structuring-style, 6 ordinary regulatory; 1 rep each; `ComplianceAgentGraph.handle()`; `eval/run_haiku_answer_tokens.py`, raw rows in `eval/haiku_answer_tokens_results.json`):

| Condition | max_tokens | Thinking | Template fallbacks | Cost (12 runs) | Mean latency |
|---|---|---|---|---|---|
| A: old default | 1200 | default (medium) | 3 / 12 (all `max_tokens`) | $0.0099 | 5.9 s |
| B: raise cap | 4096 | default (medium) | 0 / 12 | $0.0111 | 6.0 s |
| C: thinking off | 1200 | off | 0 / 12 | $0.0065 | 2.6 s |
| D: shipped (answer call only) | 1200 | off | 0 / 12 | $0.0063 | 2.7 s |

- In A every call carried a thinking block and answers averaged 1025 output tokens against the 1200 cap (several at 1137-1200). Thinking-off answers averaged 427 tokens (max 600). No empty-content case occurred in these runs.
- B and C fixed the truncation. C is 35% cheaper and 2.3x faster than A; B costs 12% more than A. B and C answers (3 queries read side by side) both cite the sections and say structuring is prohibited under 31 CFR 1010.314.

**Change.** The summarize node of `ComplianceAgentGraph` uses a private `AnthropicSummarizer` copy with thinking off, for `claude-haiku-5-5` only (it shares `usage_totals` with the original). Override with `COMPLIANCE_ANSWER_REASONING_EFFORT=off|low|medium|high|default` (`default` = old request). The structuring yes/no check, the `escalate` node, other agents and other models are unchanged. `MAX_TOKENS` was not raised.

**Caveats.** n = 12, 1 rep: 3 of 12 is a large effect but the exact old rate (UI test saw 5 of 7) is noisy. Answer quality was read on 3 queries, not graded. Other Haiku callers that send long prompts (Research synthesis, Orchestrator composer, parse/synthesis calls in the simulation agents) were not measured and still use the default.
