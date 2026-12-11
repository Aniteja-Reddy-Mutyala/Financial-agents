"""Repeated-run planner/verifier routing check on eval/planner_heldout.json
(written BEFORE the #18 prompt change; do not edit to improve numbers).
Usage: LLM_PROVIDER=bedrock python3 eval/run_planner_heldout.py [--reps 5] [--dataset PATH] [--with-verifier]
"""
import call_timeout; call_timeout.install()  # per-call wall-clock timeout (EVAL_CALL_TIMEOUT, default 90s)
import argparse, json, sys
from collections import Counter
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src")); sys.path.insert(0, str(HERE))
from run_ecosystem_eval import score_case
from planner_agent import PlannerGraph
from verifier_agent import VerifierGraph

ap = argparse.ArgumentParser()
ap.add_argument("--reps", type=int, default=5)
ap.add_argument("--dataset", default=str(HERE / "planner_heldout.json"))
ap.add_argument("--with-verifier", action="store_true")
a = ap.parse_args()
data = json.loads(Path(a.dataset).read_text())
p = PlannerGraph(); v = VerifierGraph(llm=p.llm) if a.with_verifier else None
tot = ok = fp = okn = 0; miss = Counter()
for _ in range(a.reps):
    for c in data:
        r = score_case(c, p, v)
        tot += 1; ok += bool(r.get("routing_correct"))
        if not r.get("routing_correct"): miss[(c["query"], str(c["expected_agents"]), str(r.get("actual_agents")))] += 1
        elif "verifier_valid" in r:
            okn += 1; fp += not r["verifier_valid"]
print(f"routing {ok}/{tot} = {ok/tot:.1%}" + (f"; verifier false rejections {fp}/{okn}" if a.with_verifier else ""))
for k, n in miss.most_common(): print(f"  {n}/{a.reps} {k}")
