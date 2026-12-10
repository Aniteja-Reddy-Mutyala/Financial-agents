"""Offline probe for GitHub #41: do SOX questions that never say "SOX" reach the SOX sections?

Runs the REAL compliance path (agents.classify_intent_node -> planner_node -> retriever_node) with cached
query embeddings (eval/sox_steer_query_cache.npz; a miss raises unless --embed, a few cents at most).
No answer LLM is called. Queries: eval/sox_steer_queries.json (written before any change).

  python3 eval/sox_steer_probe.py [--embed] [-v]

Per SOX set: intent == sox_internal_controls, any gold section in the top 3, and "bleed" (a non-SOX CFR
title in the top 3). For the `other` set (non-SOX questions that share vocabulary): "false steer" = a
SOX section in the top 3 or the SOX intent.
"""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
sys.path.insert(0, str(HERE))

from retrieval_harness import CachedEmbedder  # noqa: E402

SOX_PREFIX = ("17 CFR", "29 CFR 1980")


def run(q, base, clf):
    import agents

    state = {"query": q, "trace": []}
    state.update(agents.classify_intent_node(state, intent_clf=clf))
    state.update(agents.planner_node(state))
    state.update(agents.retriever_node(state, retriever=base))
    got = [h["source_id"] for h in state["evidence"][:3]]
    return state["intent"]["intent"], state.get("regime"), got


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--embed", action="store_true")
    ap.add_argument("-v", "--verbose", action="store_true")
    ap.add_argument("--sets", nargs="+", default=["dev", "heldout", "other"])
    a = ap.parse_args(argv)
    from classifier import IntentClassifier
    from retriever import Retriever

    emb = CachedEmbedder(cache_path=HERE / "sox_steer_query_cache.npz", allow_live=a.embed)
    base = Retriever.build(embedder=emb)
    clf = IntentClassifier()
    data = json.loads((HERE / "sox_steer_queries.json").read_text())
    out = {}
    for name in a.sets:
        rows = []
        for it in data[name]:
            intent, regime, got = run(it["q"], base, clf)
            sox_hit = any(g.startswith(SOX_PREFIX) for g in got)
            if name == "other":
                r = {"false_steer": intent == "sox_internal_controls" or sox_hit, "right_title": any(g.startswith(it["regime"]) for g in got)}
            else:
                r = {"intent": intent == "sox_internal_controls", "gold": any(g in it["gold"] for g in got),
                     "bleed": any(not g.startswith(SOX_PREFIX) for g in got)}
            rows.append(r)
            if a.verbose:
                print(f"  [{name}] {r}  intent={intent} regime={regime} {got}  {it['q'][:60]}")
        n = len(rows)
        if name == "other":
            print(f"{name:8s} n={n}  false-steer {sum(r['false_steer'] for r in rows)}  right-title@3 {sum(r['right_title'] for r in rows)}")
        else:
            print(f"{name:8s} n={n}  intent-SOX {sum(r['intent'] for r in rows)}  gold@3 {sum(r['gold'] for r in rows)}  bleed {sum(r['bleed'] for r in rows)}")
        out[name] = rows
    emb.save()
    return out


if __name__ == "__main__":
    main()
