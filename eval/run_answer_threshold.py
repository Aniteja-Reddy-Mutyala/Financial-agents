"""Hints-off vs hints-on answer check on eval/answer_threshold_heldout.json
(34 yes/no dollar-threshold questions + 6 non-threshold regression queries,
written BEFORE the #16/#17 code change; do not edit to improve numbers).

Retrieval is done once per query and cached in-process, so every condition
and rep sees identical evidence and only the answer LLM varies.

Usage (Bedrock Nova Micro; ~$0.05 for 3 conditions x 3 reps):
  set -a && source .env && set +a && unset LANGFUSE_PUBLIC_KEY LANGFUSE_SECRET_KEY LANGFUSE_HOST
  LLM_PROVIDER=bedrock python3 eval/run_answer_threshold.py --reps 3 --conditions baseline,old,new
  python3 eval/run_answer_threshold.py --retrieval-only     # no LLM calls
"""
import call_timeout; call_timeout.install()  # per-call wall-clock timeout (EVAL_CALL_TIMEOUT, default 90s)
import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))

import agents  # noqa: E402
from answer_hints import answer_hints as old_hints  # noqa: E402
from threshold_facts import threshold_block  # noqa: E402

SUFFIX = " Begin your answer with exactly 'Yes' or 'No'."
CONDITIONS = {
    "baseline": lambda q, intent, ids: "",
    "old": old_hints,
    "new": lambda q, intent, ids: threshold_block(q, ids),
}


class CachedRetriever:
    def __init__(self, inner):
        self.inner, self.cache = inner, {}

    def search(self, query, *args, **kw):
        key = (query, args, json.dumps(kw, default=str, sort_keys=True))
        if key not in self.cache:
            self.cache[key] = self.inner.search(query, *args, **kw)
        return self.cache[key]


def verdict(answer: str):
    m = re.match(r"\W*(yes|no)\b", answer or "", re.I)
    return m.group(1).lower() if m else None


def score(case, result):
    v = getattr(result, "verification", None) or {}
    cites = v.get("retrieved_citations") or v.get("citations", [])
    answer = result.answer or ""
    body = answer.split("\n\nCitations:")[0]
    retrieved = any(case["section"] in c for c in cites)
    if case["kind"] == "threshold":
        return {"ok": verdict(body) == case["expected"], "retrieved": retrieved, "verdict": verdict(body)}
    ok = all(any(s in body.lower() for s in grp) for grp in case["must_contain"]) and retrieved
    return {"ok": ok, "retrieved": retrieved}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--conditions", default="baseline,old,new")
    ap.add_argument("--retrieval-only", action="store_true")
    ap.add_argument("--out", default=str(HERE / "answer_threshold_results.json"))
    a = ap.parse_args()
    cases = json.loads((HERE / "answer_threshold_heldout.json").read_text())

    graph = agents.ComplianceAgentGraph()
    graph.retriever = CachedRetriever(graph.retriever)
    graph.app = graph._build_graph()

    if a.retrieval_only:
        for c in cases:
            q = c["query"] + (SUFFIX if c["kind"] == "threshold" else "")
            state = {"query": q, "trace": []}
            state.update(agents.classify_intent_node(state, intent_clf=graph.intent_clf))
            state.update(agents.planner_node(state))
            state.update(agents.retriever_node(state, retriever=graph.retriever))
            state.update(agents.verifier_node(state))
            ids = state["verification"]["citations"]
            hit = any(c["section"] in i for i in ids)
            block = threshold_block(q, ids) if c["kind"] == "threshold" else ""
            print(f"{c['id']:>2} retrieved={hit!s:5} facts={block.count(chr(10)):>1} intent={state['intent']['intent']:<14} {c['query'][:70]}")
        return

    totals = defaultdict(lambda: defaultdict(lambda: [0, 0, 0]))  # cond -> kind -> [ok, n, retrieved_ok]
    per_case = defaultdict(lambda: defaultdict(int))
    wrong = defaultdict(list)
    for cond in a.conditions.split(","):
        agents._answer_hints = CONDITIONS[cond]
        for rep in range(a.reps):
            for c in cases:
                q = c["query"] + (SUFFIX if c["kind"] == "threshold" else "")
                r = score(c, graph.handle(q))
                t = totals[cond][c["kind"]]
                t[0] += r["ok"]; t[1] += 1; t[2] += r["retrieved"] and r["ok"]
                per_case[cond][c["id"]] += r["ok"]
                if not r["ok"]:
                    wrong[cond].append((c["id"], r))
    for cond, kinds in totals.items():
        for kind, (ok, n, _) in kinds.items():
            print(f"{cond:<9} {kind:<10} {ok}/{n} = {ok / n:.1%}")
    Path(a.out).write_text(json.dumps({
        "reps": a.reps,
        "totals": {c: {k: v[:2] for k, v in kk.items()} for c, kk in totals.items()},
        "per_case_correct_of_reps": {c: dict(d) for c, d in per_case.items()},
    }, indent=1))
    print("\nper-case correct/reps:")
    ids = [c["id"] for c in cases]
    for cond in per_case:
        print(f"{cond:<9}", " ".join(f"{i}:{per_case[cond][i]}" for i in ids))


if __name__ == "__main__":
    main()
