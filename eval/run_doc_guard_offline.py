"""Offline (no LLM, free) check of the issue-#22 document-review guard.
A stub planner emits the failure mode being guarded against ("research:" or
"none") for every query; we count how often plan_node's guard turns that
into "document". Positives (expected document) should flip; negatives
(expected anything else) must NOT. Worst-case simulation: it doesn't
measure the real planner's own routing (that needs the live planner run).
Usage: python3 eval/run_doc_guard_offline.py [dataset.json ...]"""
import json, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
from planner_agent import plan_node, DEFAULT_AVAILABLE_AGENTS

class Stub:
    def __init__(self, reply): self.reply = reply
    def chat(self, *a, **k): return self.reply

def agents(query, reply):
    st = plan_node({"query": query, "trace": []}, llm=Stub(reply), available_agents=list(DEFAULT_AVAILABLE_AGENTS))
    return {s["agent"] for s in st["subtasks"]}

files = sys.argv[1:] or [str(p) for p in sorted(HERE.glob("planner_*docstatus*.json"))]
for f in files:
    data = json.loads(Path(f).read_text())
    for reply in ("research: x", "none: x"):
        flipped = [c["query"] for c in data if agents(c["query"], reply) == {"document"}]
        pos = [c for c in data if c["expected_agents"] == ["document"]]
        hit = sum(c["query"] in flipped for c in pos)
        bad = [q for q in flipped if q not in {c["query"] for c in pos}]
        print(f"{Path(f).name:38s} stub={reply[:8]:9s} doc-positives routed to document {hit}/{len(pos)}; false flips {len(bad)}/{len(data)-len(pos)}")
        for q in bad: print("   FALSE FLIP:", q)
