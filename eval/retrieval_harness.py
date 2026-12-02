"""Offline retrieval harness with section-level held-out metrics (issues #14, #15).

Why this exists: the old "expected CFR prefix" check is saturated (100%), so it
can't tell a retrieval change from noise. This scores what actually matters:

- Security-Rule queries ("s" sets): do the right sections (45 CFR 164.308/.310/
  .312 ...) appear in the top-3? (recall@3 over the query's gold sections)
- Large-section queries ("p" sets): is the right section in the top-3 AND does
  the evidence text handed to the LLM contain the paragraph that answers the
  question (a gold phrase, e.g. "satisfactory assurance" for 164.512(e))?
- regress: any gold section in the top-3 across BSA/FDA/SOX/HIPAA, plus the
  #1383 subpoena query.

Queries live in retrieval_queries.json (written before any retrieval change).
Retrieval goes through the REAL agents.planner_node/retriever_node (raw +
intent-padded query merge, prefer/demote), so numbers match the live pipeline.
Query embeddings are cached in retrieval_query_cache.npz; re-scoring a variant
is free. A cache miss raises unless --embed is passed (real, billed Bedrock
Titan query embeddings: a few hundred tokens each, effectively free).

Variants (see VARIANTS) subclass Retriever, reuse the cached matrix, and need
no re-embedding.

    python3 eval/retrieval_harness.py                       # all variants, all sets
    python3 eval/retrieval_harness.py --embed               # fill the cache first
    python3 eval/retrieval_harness.py --variants baseline hybrid --sets heldout_p -v
"""
import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from retriever import Retriever  # noqa: E402

QUERIES_PATH = Path(__file__).resolve().parent / "retrieval_queries.json"
CACHE_PATH = Path(__file__).resolve().parent / "retrieval_query_cache.npz"
SET_NAMES = ("dev_s", "heldout_s", "dev_p", "heldout_p", "regress")
TOP_K = 3
AGG_PAD = 0.10


# --- cached query embeddings ---------------------------------------------


class CachedEmbedder:
    """Drop-in for BedrockEmbedder.embed_query backed by an on-disk cache."""

    def __init__(self, cache_path=CACHE_PATH, allow_live=False):
        self.cache_path = Path(cache_path)
        self.allow_live = allow_live
        self.vecs = {}
        self.dirty = False
        if self.cache_path.exists():
            data = np.load(self.cache_path)
            self.vecs = dict(zip(data["texts"].tolist(), data["matrix"]))

    def embed_query(self, text):
        if text not in self.vecs:
            if not self.allow_live:
                raise RuntimeError(
                    f"query embedding not cached: {text!r} — rerun with --embed (billed Bedrock call)"
                )
            self.vecs[text] = self._live(text)
            self.dirty = True
            self._new = getattr(self, "_new", 0) + 1
            if self._new % 10 == 0:
                self.save()  # incremental: a throttled/aborted run keeps progress
        return self.vecs[text]

    def _live(self, text, attempts=8):
        """One billed Titan query embedding, paced and patiently retried (the
        account is shared with other jobs and throttles easily)."""
        import time

        from bedrock_embeddings import BedrockEmbeddingUnavailable

        if not hasattr(self, "_embedder"):
            from bedrock_embeddings import BedrockEmbedder

            self._embedder = BedrockEmbedder()
        for k in range(attempts):
            try:
                time.sleep(0.4)
                return np.asarray(self._embedder.embed_query(text), dtype=np.float32)
            except BedrockEmbeddingUnavailable:
                if k == attempts - 1:
                    raise
                time.sleep(10 * (k + 1))

    def save(self):
        if self.dirty:
            texts = sorted(self.vecs)
            np.savez_compressed(
                self.cache_path,
                texts=np.array(texts),
                matrix=np.stack([self.vecs[t] for t in texts]).astype(np.float32),
            )
            self.dirty = False


# --- variants -------------------------------------------------------------


class VariantRetriever(Retriever):
    """Experiment wrapper over the (shipped) Retriever. Defaults reproduce the
    pre-change behaviour, so `baseline` stays comparable after a change ships:

    agg_alpha  section-level ranking (candidate 1, NOT shipped): a section's
               rank score is (1-alpha)*best_chunk + alpha*mean(top-3 chunks,
               missing slots padded with best - AGG_PAD). Returned `score`
               stays the raw best-chunk cosine (MIN_SCORE unaffected).
    legacy     evidence = best chunk +/- 1 neighbour + leading chunk (the
               pre-#15 behaviour). legacy=False uses Retriever._evidence_text
               (candidate 2, shipped: leading chunk + top-3 chunks by fused
               dense + BM25 within the section).
    """

    def __init__(self, base, agg_alpha=0.0, legacy=True):
        super().__init__(base.chunks, base.matrix, base.embedder)
        self.agg_alpha, self.legacy = agg_alpha, legacy

    def _evidence(self, idx, query, sims):
        return self._text_with_neighbors(idx) if self.legacy else self._evidence_text(idx, query, sims)

    def _text_with_neighbors(self, idx):
        """The pre-#15 evidence window (kept here only as the baseline)."""
        c = self.chunks[idx]
        parts = [c.text]
        if idx > 0 and self.chunks[idx - 1].source_id == c.source_id:
            parts.insert(0, self.chunks[idx - 1].text)
        if idx < len(self.chunks) - 1 and self.chunks[idx + 1].source_id == c.source_id:
            parts.append(self.chunks[idx + 1].text)
        first = self._range[c.source_id][0]
        if first < idx - 1:
            parts.insert(0, self.chunks[first].text)
        return " ".join(parts)

    def search(self, query, top_k=3, prefer=(), demote=()):
        if not query or not query.strip():
            return []
        from retriever import DEMOTE_PENALTY, DOMAIN_BOOST

        qv = np.asarray(self.embedder.embed_query(query), dtype=np.float32)
        sims = self.matrix @ qv
        adjusted = sims + self._stub_adj
        if prefer or demote:
            prefer, demote = tuple(prefer), tuple(demote)
            adjusted = adjusted + np.array(
                [
                    (DOMAIN_BOOST if prefer and c.source_id.startswith(prefer) else 0.0)
                    - (DEMOTE_PENALTY if demote and c.source_id.startswith(demote) else 0.0)
                    for c in self.chunks
                ],
                dtype=np.float32,
            )
        order = []  # (rank_score, best_idx)
        for sid, (lo, hi) in self._range.items():
            seg = adjusted[lo:hi]
            best = lo + int(np.argmax(seg))
            top = np.sort(seg)[::-1][:3]
            # a section with <3 chunks has fewer chances to match: pad the
            # missing slots with (best - AGG_PAD), a modest fixed penalty
            padded = np.concatenate([top, np.full(3 - len(top), top[0] - AGG_PAD)])
            rank = (1 - self.agg_alpha) * seg.max() + self.agg_alpha * padded.mean()
            order.append((rank, best))
        order.sort(key=lambda t: -t[0])
        results = []
        for _, idx in order:
            if len(results) >= top_k:
                break
            score = float(sims[idx])
            if score <= 0:
                continue
            c = self.chunks[idx]
            results.append(
                {
                    "chunk_id": c.chunk_id,
                    "source_id": c.source_id,
                    "title": c.title,
                    "text": self._evidence(idx, query, sims),
                    "score": score,
                }
            )
        return results


VARIANTS = {
    "baseline": lambda base: VariantRetriever(base),  # pre-change: best chunk +/- 1 neighbour
    "shipped": lambda base: base,  # current Retriever (hybrid evidence selection)
    "agg0.5": lambda base: VariantRetriever(base, agg_alpha=0.5),
    "agg1.0": lambda base: VariantRetriever(base, agg_alpha=1.0),
    "agg0.5+hybrid": lambda base: VariantRetriever(base, agg_alpha=0.5, legacy=False),
    "agg1.0+hybrid": lambda base: VariantRetriever(base, agg_alpha=1.0, legacy=False),
}


# --- scoring --------------------------------------------------------------


def load_queries(path=QUERIES_PATH):
    data = json.loads(Path(path).read_text())
    if Path(path).resolve() == QUERIES_PATH.resolve():
        return {k: v for k, v in data.items() if k in SET_NAMES}
    return {k: v for k, v in data.items() if not k.startswith("_")}


def validate_phrases(queries, kb_path=None):
    """Every gold phrase must exist in its gold section's KB text (guards
    against a typo silently making a query unanswerable). Returns problems."""
    kb = {r["id"]: r["text"].lower() for r in json.loads(Path(kb_path or ROOT / "data" / "kb.json").read_text())}
    bad = []
    for name, items in queries.items():
        for it in items:
            sections = [it["section"]] if "section" in it else it.get("gold", [])
            for ph in it.get("phrases", []):
                if not any(ph.lower() in kb.get(s, "") for s in sections):
                    bad.append((name, it["q"], ph))
            for s in sections:
                if s not in kb:
                    bad.append((name, it["q"], s))
    return bad


def run_query(retriever, q, clf):
    """The live compliance retrieval path for one query (agents.planner_node +
    retriever_node), with the given retriever."""
    import agents

    state = {"query": q, "intent": clf.predict(q), "trace": []}
    state["plan"] = agents.planner_node(state)["plan"]
    return agents.retriever_node(state, retriever=retriever)["evidence"]


def score_item(name, item, hits):
    """Per-query result dict. Keys: ok (bool, headline pass), plus detail."""
    got = [h["source_id"] for h in hits[:TOP_K]]
    if name.endswith("_s"):
        gold = item["gold"]
        found = [g for g in gold if g in got]
        recall = len(found) / min(TOP_K, len(gold))
        return {"recall": recall, "full": recall >= 1.0, "any": bool(found), "got": got}
    if name.endswith("_p"):
        sec_hit = [h for h in hits[:TOP_K] if h["source_id"] == item["section"]]
        evid = bool(sec_hit) and any(p.lower() in sec_hit[0]["text"].lower() for p in item["phrases"])
        words = sum(len(h["text"].split()) for h in hits[:TOP_K])
        return {"section": bool(sec_hit), "evidence": evid, "words": words, "got": got}
    any_hit = any(g in got for g in item["gold"])
    out = {"any": any_hit, "got": got}
    if "phrases" in item:
        h = [x for x in hits[:TOP_K] if x["source_id"] in item["gold"]]
        out["evidence"] = bool(h) and any(p.lower() in h[0]["text"].lower() for p in item["phrases"])
    return out


def summarize(name, results):
    n = len(results)
    if name.endswith("_s"):
        return (
            f"recall@3 {sum(r['recall'] for r in results) / n:.3f}  "
            f"full {sum(r['full'] for r in results)}/{n}  any {sum(r['any'] for r in results)}/{n}"
        )
    if name.endswith("_p"):
        return (
            f"section@3 {sum(r['section'] for r in results)}/{n}  "
            f"evidence-has-paragraph {sum(r['evidence'] for r in results)}/{n}  "
            f"avg evidence words {sum(r['words'] for r in results) / n:.0f}"
        )
    s = f"any-gold@3 {sum(r['any'] for r in results)}/{n}"
    ev = [r["evidence"] for r in results if "evidence" in r]
    return s + (f"  subpoena-evidence {sum(ev)}/{len(ev)}" if ev else "")


def headline(name, r):
    if name.endswith("_s"):
        return r["recall"]
    if name.endswith("_p"):
        return int(r["evidence"])
    return int(r["any"])


def _scored(base, name, items, variants, clf):
    """Score `items` under every variant. An item whose query embedding is not
    cached (stale after an intent-description change; fixed with --embed) is
    skipped for ALL variants so they stay comparable. Returns (items, {variant: results})."""
    keep, rows = [], {v: [] for v in variants}
    for it in items:
        try:
            per = {v: score_item(name, it, run_query(VARIANTS[v](base), it["q"], clf)) for v in variants}
        except RuntimeError as exc:
            if "not cached" not in str(exc):
                raise
            print(f"  (skipped, uncached) {it['q'][:60]}")
            continue
        keep.append(it)
        for v in variants:
            rows[v].append(per[v])
    return keep, rows


def evaluate(base, queries, variants, clf, verbose=False):
    table = {v: {} for v in variants}
    queries = dict(queries)
    for name, items in list(queries.items()):
        queries[name], rows = _scored(base, name, items, variants, clf)
        for v in variants:
            table[v][name] = rows[v]
    for name, items in queries.items():
        print(f"\n== {name} (n={len(items)})")
        for vname in variants:
            print(f"  {vname:16s} {summarize(name, table[vname][name])}")
        ref = next((r for r in ("baseline",) if r in table), None)
        if verbose and ref:
            for vname in variants:
                if vname == ref:
                    continue
                for it, b, v in zip(items, table[ref][name], table[vname][name]):
                    hb, hv = headline(name, b), headline(name, v)
                    if hb != hv:
                        print(f"    [{vname}] {'GAIN' if hv > hb else 'LOSS'}: {it['q'][:70]}  {b['got']} -> {v['got']}")
    return table


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variants", nargs="+", default=list(VARIANTS))
    ap.add_argument("--sets", nargs="+", default=None, help="default: every set in the queries file")
    ap.add_argument("--queries", default=str(QUERIES_PATH), help="queries JSON (default retrieval_queries.json; the issue #14 remainder sets are in retrieval_remainder_queries.json)")
    ap.add_argument("--embed", action="store_true", help="allow billed Bedrock query embeddings to fill the cache")
    ap.add_argument("-v", "--verbose", action="store_true", help="list per-query gains/losses vs baseline")
    args = ap.parse_args(argv)

    queries = {k: v for k, v in load_queries(args.queries).items() if k in (args.sets or load_queries(args.queries))}
    bad = validate_phrases(queries)
    if bad:
        for b in bad:
            print("BAD GOLD:", b)
        return 1
    from classifier import IntentClassifier

    embedder = CachedEmbedder(allow_live=args.embed)
    base = Retriever.build(embedder=embedder)
    evaluate(base, queries, args.variants, IntentClassifier(), verbose=args.verbose)
    embedder.save()
    return 0


if __name__ == "__main__":
    sys.exit(main())
