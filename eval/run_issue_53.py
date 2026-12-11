"""Live answer check for GitHub #53 (mixed-regime questions, HHS "immediately", CTR/retention citations).

Cases: eval/issue_53_cases.json (dev + held-out, fixed BEFORE the fix; do not edit to improve numbers).
Scoring is code-only, reusing run_issue_40_41.score_issue (regex `must` groups, `must_not`, and a
retrieved-citation check). Real Bedrock calls: keep --reps small.

  set -a && source .env && set +a && unset LANGFUSE_PUBLIC_KEY LANGFUSE_SECRET_KEY LANGFUSE_HOST
  python3 eval/run_issue_53.py --set dev --reps 3 --out /tmp/x.json
"""
import call_timeout; call_timeout.install()  # per-call wall-clock timeout (EVAL_CALL_TIMEOUT, default 90s)
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
sys.path.insert(0, str(HERE))

import agents  # noqa: E402
import run_answer_threshold as rat  # noqa: E402
from run_issue_40_41 import score_issue  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="dev", choices=["dev", "heldout", "heldout2", "both", "h3"])
    ap.add_argument("--file", default="issue_53_cases.json", help="case file in eval/ (issue_53b_cases.json holds set h3)")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    cases = [c for c in json.loads((HERE / a.file).read_text()) if a.set in ("both", c["set"])]
    graph = agents.ComplianceAgentGraph()
    graph.retriever = rat.CachedRetriever(graph.retriever)
    graph.app = graph._build_graph()
    per_case, inv, answers = defaultdict(int), defaultdict(int), defaultdict(list)
    for _ in range(a.reps):
        for c in cases:
            r = graph.handle(c["query"])
            ok, bad = score_issue(c, r)
            per_case[c["id"]] += ok
            inv[c["id"]] += bad
            answers[c["id"]].append((ok, r.answer))
    total = sum(per_case.values())
    print(f"TOTAL {total}/{len(cases) * a.reps}")
    print("per case:", {c["id"]: f"{per_case[c['id']]}/{a.reps}" for c in cases})
    print("invented-citation answers:", {k: v for k, v in inv.items() if v})
    Path(a.out).write_text(json.dumps({"reps": a.reps, "per_case": per_case, "invented": inv, "answers": answers}, indent=1))


if __name__ == "__main__":
    main()
