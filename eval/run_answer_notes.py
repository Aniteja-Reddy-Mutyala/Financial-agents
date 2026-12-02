"""Notes-off vs notes-on answer check on eval/answer_notes_heldout.json (issue #16).

24 note-topic queries (SAR confidentiality / CDD minimum / subpoena; 5 phrased so
answer_hints.domain_notes fires, 3 paraphrased so it does not) + 6 regression
queries where the note must not mislead. Written BEFORE any #16 code change;
do not edit to improve numbers. Scoring is code-only (cited-section and concept
substrings, every group must match) - no judge model.

Retrieval is cached in-process per query, so every condition and rep sees
identical evidence; only the answer LLM varies. NOTE: retrieval embeds each new
query with real (billed, ~free) Bedrock Titan; answers use Bedrock Nova Micro.

  set -a && source .env && set +a && unset LANGFUSE_PUBLIC_KEY LANGFUSE_SECRET_KEY LANGFUSE_HOST
  LLM_PROVIDER=bedrock python3 eval/run_answer_notes.py --reps 3 --conditions baseline,old
  python3 eval/run_answer_notes.py --retrieval-only   # embeds 30 queries, no answer calls
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))

from threshold_facts import threshold_block  # noqa: E402

CONDITIONS = {
    "baseline": lambda q, intent, ids: threshold_block(q, ids),  # notes off
}


def score(case, answer, retrieved_ids):
    """(ok, retrieved): every must_contain group has a substring in the answer
    body (case-insensitive); no must_not substring; for note cases the target
    section must have been retrieved."""
    body = (answer or "").split("\n\nCitations:")[0].lower()
    ok = all(any(s.lower() in body for s in grp) for grp in case["must_contain"])
    ok = ok and not any(s.lower() in body for s in case.get("must_not", []))
    retrieved = not case.get("section") or any(case["section"] in i for i in retrieved_ids)
    return ok and retrieved, retrieved


def summarize(rows):
    """rows: (case, ok) -> {group: [ok, n]} grouped by topic and by note_fires."""
    out = defaultdict(lambda: [0, 0])
    for case, ok in rows:
        keys = [case["topic"]]
        if case["kind"] == "note":
            keys.append("fires" if case["note_fires"] else "paraphrase")
        else:
            keys.append("regression")
        for k in set(keys + ["all"]):
            out[k][0] += ok
            out[k][1] += 1
    return dict(out)


def main():
    import agents
    from answer_hints import answer_hints as old_hints
    CONDITIONS["old"] = old_hints

    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--conditions", default="baseline,old")
    ap.add_argument("--retrieval-only", action="store_true")
    ap.add_argument("--out", default=str(HERE / "answer_notes_results.json"))
    a = ap.parse_args()
    cases = json.loads((HERE / "answer_notes_heldout.json").read_text())

    from run_answer_threshold import CachedRetriever
    graph = agents.ComplianceAgentGraph()
    graph.retriever = CachedRetriever(graph.retriever)
    graph.app = graph._build_graph()

    if a.retrieval_only:
        for c in cases:
            state = {"query": c["query"], "trace": []}
            state.update(agents.classify_intent_node(state, intent_clf=graph.intent_clf))
            state.update(agents.planner_node(state))
            state.update(agents.retriever_node(state, retriever=graph.retriever))
            state.update(agents.verifier_node(state))
            ids = state["verification"]["citations"]
            hit = bool(c.get("section")) and any(c["section"] in i for i in ids)
            print(f"{c['id']:>2} {c['topic']:<10} retrieved={hit!s:5} ids={ids} {c['query'][:60]}")
        return

    results, per_case = {}, defaultdict(lambda: defaultdict(int))
    for cond in a.conditions.split(","):
        agents._answer_hints = CONDITIONS[cond]
        rows = []
        for _ in range(a.reps):
            for c in cases:
                r = graph.handle(c["query"])
                v = getattr(r, "verification", None) or {}
                ids = v.get("retrieved_citations") or v.get("citations", [])
                ok, _ = score(c, r.answer, ids)
                rows.append((c, ok))
                per_case[cond][c["id"]] += ok
        results[cond] = summarize(rows)
        print(cond, {k: f"{v[0]}/{v[1]}" for k, v in results[cond].items()})
    Path(a.out).write_text(json.dumps({"reps": a.reps, "totals": results,
                                       "per_case": {c: dict(d) for c, d in per_case.items()}}, indent=1))


if __name__ == "__main__":
    main()
