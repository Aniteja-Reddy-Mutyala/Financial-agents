# Issue re-test 2026-12-07 (main at c0e4e40 + 736d26f, live, temp stores, no Langfuse)

Script: eval/issue_retest_2026-12-07.py; raw results: eval/issue_retest_2026-12-07_results_{a,b,c}.json
(a = #49/#52/#59 direct agents, b = first #58/#41 run, c = rerun of #58 with a fixed store-diff check, #41b/c, #52 via orchestrator).
Spend about $0.19 (metered Haiku 5.5 about $0.17 at $0.10/$0.50 per M, plus Nova/Titan allowance), cap $0.25.

| Issue | Result | Evidence |
|---|---|---|
| #59 | PASS, closed | 10 wordings x3 + orchestrator "Show me case 11" 2/2, all pass, zero store writes on reads |
| #58 | PASS, closed | exact message 3/3 + 3 new wordings 8/8: compliance only, no writes; action control opened 1 case |
| #49 | FAIL, open | cases/documents pass 3/3; "List the low severity notifications" 0/3: no severity filter, "Showing 10 of 26" |
| #52 | FAIL (partial), open | no wrong approval / no fake #2 in any run; but "Is it approved yet?" via orchestrator 0/3 ("no documents to list" while one pending exists); bare "whats the status of that one?" without history 0/3 |
| #41 | not closed | 41a 3/3, 41b 3/3, 41c 3/3, 41e 2/2 SOX-grounded; 41d: 229.308 mentioned (not retrieved) in 3 of 5 runs as a "not covered" note; original multi-part chat not reproduced |

Note: the script's 41b/41c "13a-14 labelled as 404" flag and 52e "claims approved" flag were false positives (answers said 302 is separate from 404; echo of the question), re-judged by hand.
