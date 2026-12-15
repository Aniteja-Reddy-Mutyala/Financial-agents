"""Issue #111 measurement: plain-wording Security Rule questions routed to research.
Planner raw replies are cached (free Groq by default) so the code guard is measured offline against the SAME replies.
Usage: python3 eval/run_issue_111.py [--set dev|heldout] [--reps 3] [--refresh]
Writes/reads eval/issue_111_cache.json. Baseline = plan_node with the guard off, candidate = guard on."""
import call_timeout; call_timeout.install()  # per-call wall-clock timeout (EVAL_CALL_TIMEOUT, default 90s)
import argparse, json, sys, os
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src")); sys.path.insert(0, str(HERE))
import planner_agent as pa
from orchestrator_prompts import PLANNER_SYSTEM_PROMPT, build_planner_message

ap = argparse.ArgumentParser()
ap.add_argument("--set", default="dev"); ap.add_argument("--reps", type=int, default=3); ap.add_argument("--refresh", action="store_true")
a = ap.parse_args()
sets = json.loads((HERE / "issue_111_sets.json").read_text())[a.set]
cache_path = HERE / "issue_111_cache.json"
cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}
AVAIL = list(pa.DEFAULT_AVAILABLE_AGENTS)

class Replay:
    def __init__(self, raw): self.raw = raw; self.model_id = "replay"
    def chat(self, system, user): return self.raw

live = None
for item in sets:
    key = item["q"]
    have = cache.get(key, [])
    if len(have) < a.reps:
        if live is None:
            from agent_common import default_llm
            live = default_llm()
        for _ in range(a.reps - len(have)):
            try: have.append(live.chat(PLANNER_SYSTEM_PROMPT, build_planner_message(key, "", None)))
            except Exception as e: have.append("")
        cache[key] = have
cache_path.write_text(json.dumps(cache, indent=1))

def agents_for(q, raw, guard):
    old = getattr(pa, "SECURITY_RECORD_GUARD", None)
    if old is not None: pa.SECURITY_RECORD_GUARD = guard
    try:
        st = pa.plan_node({"query": q, "trace": []}, llm=Replay(raw), available_agents=set(AVAIL))
    finally:
        if old is not None: pa.SECURITY_RECORD_GUARD = old
    return {s["agent"] for s in st["subtasks"]}

for guard in (False, True):
    ok = tot = 0; bad = []
    for item in sets:
        for raw in cache[item["q"]][: a.reps]:
            ag = agents_for(item["q"], raw, guard)
            good = ("compliance" in ag) if item["expected"] == "compliance" else ("compliance" not in ag)
            tot += 1; ok += good
            if not good: bad.append((item["q"], sorted(ag)))
    print(f"{a.set} guard={'on ' if guard else 'off'}: {ok}/{tot}")
    for q, ag in sorted(set((q, tuple(x)) for q, x in bad)): print("   miss:", q, ag)
