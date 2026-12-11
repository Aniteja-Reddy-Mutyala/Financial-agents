"""A/B of retrieval modes (baseline / hybrid / rerank / hybrid_rerank) on the
frozen labelled set in retrieval_ab_cases.json (20 dev + 20 held-out queries).

Two views, both scored on the section ids that should be retrieved:
  raw       Retriever.search(question) with no keyword patches: what the retriever
            itself can do. recall@3, recall@5, MRR (first gold within top 10).
  pipeline  the real planner_node + retriever_node (keyword patches included),
            top-3 as the live agent returns it. recall@3, MRR.

Offline and free by default: query embeddings come from eval/retrieval_ab_query_cache.npz;
a missing one raises unless --embed (real Titan call, fractions of a cent each).
The LLM reranker mode makes one billed chat call per search and needs
RUN_LIVE_RERANK_EVAL=1; its replies are cached in eval/.rerank_cache.json so a
re-run is free.

    python3 eval/run_retrieval_ab.py --embed --modes baseline hybrid --sets dev
    RUN_LIVE_RERANK_EVAL=1 python3 eval/run_retrieval_ab.py --modes baseline rerank hybrid_rerank --sets dev --view raw
"""
import call_timeout; call_timeout.install()  # per-call wall-clock timeout (EVAL_CALL_TIMEOUT, default 90s)
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from retrieval_harness import CachedEmbedder, run_query  # noqa: E402

from retriever import Retriever  # noqa: E402

CASES_PATH = Path(__file__).resolve().parent / "retrieval_ab_cases.json"
LLM_MODES = ("rerank", "hybrid_rerank")
AB_QUERY_CACHE = Path(__file__).resolve().parent / "retrieval_ab_query_cache.npz"  # superset of retrieval_query_cache.npz
RERANK_CACHE = Path(__file__).resolve().parent / ".rerank_cache.json"


def metrics(gold, got):
    """recall@3, recall@5 (found / min(k, len(gold))), any@3, reciprocal rank of the first gold."""
    out = {}
    for k in (3, 5):
        found = sum(1 for g in gold if g in got[:k])
        out[f"r{k}"] = found / min(k, len(gold))
    out["any3"] = float(any(g in got[:3] for g in gold))
    out["mrr"] = next((1.0 / (i + 1) for i, s in enumerate(got[:10]) if s in gold), 0.0)
    return out


def mean(rows, key):
    return sum(r[key] for r in rows) / len(rows)


class CachedChat:
    """Wraps a `.chat()` LLM with an on-disk reply cache and a call counter."""

    def __init__(self, llm, path=RERANK_CACHE):
        self.llm, self.path, self.calls = llm, Path(path), 0
        self.cache = json.loads(self.path.read_text()) if self.path.exists() else {}

    def chat(self, system, user):
        key = hashlib.sha256((system + "\x00" + user).encode()).hexdigest()
        if key not in self.cache:
            self.calls += 1
            self.cache[key] = self.llm.chat(system, user)
            self.path.write_text(json.dumps(self.cache))
        return self.cache[key]


def build(mode, base, chat):
    r = Retriever(base.chunks, base.matrix, base.embedder, mode=mode)
    if mode in LLM_MODES:
        from reranker import LLMReranker

        r._reranker = LLMReranker(chat)
    return r


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--modes", nargs="+", default=["baseline", "hybrid"])
    ap.add_argument("--sets", nargs="+", default=["dev", "held_out"], choices=["dev", "held_out"])
    ap.add_argument("--view", nargs="+", default=["raw", "pipeline"], choices=["raw", "pipeline"])
    ap.add_argument("--embed", action="store_true", help="allow billed Titan query embeddings to fill the cache")
    ap.add_argument("-v", "--verbose", action="store_true", help="per-query rank changes vs baseline")
    args = ap.parse_args(argv)
    uses_llm = any(m in LLM_MODES for m in args.modes)
    if uses_llm and os.environ.get("RUN_LIVE_RERANK_EVAL") != "1":
        print("the rerank modes make billed chat calls: set RUN_LIVE_RERANK_EVAL=1 to run it")
        return 1

    cases = json.loads(CASES_PATH.read_text())
    embedder = CachedEmbedder(cache_path=AB_QUERY_CACHE, allow_live=args.embed)
    base = Retriever.build(embedder=embedder)
    chat = None
    if uses_llm:
        from agent_common import default_llm

        chat = CachedChat(default_llm())
    clf = None
    if "pipeline" in args.view:
        from classifier import IntentClassifier

        clf = IntentClassifier()
    retrievers = {m: build(m, base, chat) for m in args.modes}

    for set_name in args.sets:
        items = cases[set_name]
        for view in args.view:
            print(f"\n=== {set_name} ({len(items)} queries) - {view} ===")
            rows = {m: [] for m in args.modes}
            gots = {m: [] for m in args.modes}
            for it in items:
                for m, r in retrievers.items():
                    if view == "raw":
                        hits = r.search(it["q"], top_k=10)
                    else:
                        hits = run_query(r, it["q"], clf)
                    got = [h["source_id"] for h in hits]
                    gots[m].append(got)
                    rows[m].append(metrics(it["gold"], got))
            for m in args.modes:
                print(
                    f"  {m:14s} recall@3 {mean(rows[m], 'r3'):.3f}  recall@5 {mean(rows[m], 'r5'):.3f}  "
                    f"any@3 {mean(rows[m], 'any3'):.3f}  MRR {mean(rows[m], 'mrr'):.3f}"
                )
            if args.verbose and "baseline" in args.modes:
                for m in args.modes:
                    if m == "baseline":
                        continue
                    for it, b, v, gb, gv in zip(items, rows["baseline"], rows[m], gots["baseline"], gots[m]):
                        if (b["mrr"], b["r3"]) != (v["mrr"], v["r3"]):
                            tag = "GAIN" if (v["r3"], v["mrr"]) > (b["r3"], b["mrr"]) else "LOSS"
                            print(f"    [{m}] {tag} {it['id']} {it['q'][:60]}\n        gold {it['gold']}\n        base {gb[:4]}\n        new  {gv[:4]}")
    embedder.save()
    if chat:
        print(f"\nrerank chat calls made this run (uncached): {chat.calls}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
