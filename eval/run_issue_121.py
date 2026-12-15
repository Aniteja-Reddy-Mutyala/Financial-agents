"""Issue #121: do plain-wording 'who can see / who made each change' HIPAA questions retrieve the Security Rule?

Replays recorded Planner outputs (one billed Haiku planner call per query, see plan phase in the report) through the
compliance agent's real classify_intent -> plan -> retrieve nodes with cached Titan query embeddings (no LLM).
hit@3 = the gold section is among the first 3 evidence sections. Sets: eval/issue_121_sets.json.
  python3 eval/run_issue_121.py plan.json [--cache C.npz] [--embed] [-v]
"""
import argparse, json, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src")); sys.path.insert(0, str(HERE))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("plan"); ap.add_argument("--cache", default=str(HERE / "retrieval_query_cache.npz"))
    ap.add_argument("--embed", action="store_true"); ap.add_argument("-v", action="store_true")
    a = ap.parse_args()
    import agents, retrieval_harness as H
    from classifier import IntentClassifier
    from retriever import Retriever
    from subtask_schema import validated_fact_kind
    emb = H.CachedEmbedder(cache_path=a.cache, allow_live=a.embed)
    retr, clf = Retriever.build(embedder=emb), IntentClassifier()
    rows = []
    for r in json.loads(Path(a.plan).read_text())["records"]:
        q, sub = r["q"], r["subtask"]
        st = {"query": sub["task"] if sub else q, "trace": []}
        if sub:
            fk = validated_fact_kind(sub, q)
            if fk:
                st["fact_kind"] = fk
            if r["n_subtasks"] == 1 and q != st["query"]:
                st["asked"] = q
            if sub.get("record_access"):
                st["record_access"] = True
        st.update(agents.classify_intent_node(st, intent_clf=clf)); st.update(agents.planner_node(st))
        ids = [h["source_id"] for h in agents.retriever_node(st, retriever=retr)["evidence"]]
        rows.append({"set": r["set"], "q": q[:75], "gold": r["gold"], "fk": st.get("fact_kind"), "hit3": r["gold"] in ids[:3], "top": ids[:5]})
    emb.save()
    for name in dict.fromkeys(x["set"] for x in rows):
        rs = [x for x in rows if x["set"] == name]
        print(f"== {name}: hit@3 {sum(x['hit3'] for x in rs)}/{len(rs)}")
        if a.v:
            for x in rs:
                print(f"   hit3={int(x['hit3'])} fk={x['fk']} {x['q']} -> {x['top']}")

if __name__ == "__main__":
    main()
