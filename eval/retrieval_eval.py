"""Offline, answer-LLM-free retrieval evaluation (issue #19).

Runs every dataset query through the REAL ComplianceAgentGraph (real intent
classifier, planner, retriever, verifier) with a stub answer LLM, and scores
SECTION-level retrieval: did any of the case's `expected_sections` surface in
the retrieved evidence? (The structural metric in run_eval.py only checks the
CFR prefix, so retrieving the wrong section of the right title passed.)

Cost model: the only external call is embedding each distinct query string
once. Vectors are cached on disk (`eval/.query_embeddings.npz`, git-ignored
scratch), so a re-run, or a re-score after a retrieval change that does not
alter query text, is free and offline. By default a cache miss is a hard stop
(`--embed-missing` is the explicit opt-in to call Bedrock Titan for misses,
~$0.02 per 1M tokens, i.e. well under a cent for the whole dataset).

Usage:
    python3 eval/retrieval_eval.py                    # offline, cache only
    python3 eval/retrieval_eval.py --embed-missing    # fill the cache (billed, tiny)
    python3 eval/retrieval_eval.py --sample 100
"""
import call_timeout; call_timeout.install()  # per-call wall-clock timeout (EVAL_CALL_TIMEOUT, default 90s)
import argparse
import json
import random
import sys
import threading
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
sys.path.insert(0, str(HERE))

import scoring  # noqa: E402

DATASET_PATH = HERE / "dataset.json"
CACHE_PATH = HERE / ".query_embeddings.npz"
RESULTS_PATH = HERE / "retrieval_results.json"


class QueryEmbeddingMissing(Exception):
    """Offline mode hit a query string with no cached vector."""


class EmbeddingFailed(Exception):
    """Billed embedding call still failing after paced backoff retries."""


class CachingEmbedder:
    """`embed_query` with an on-disk cache. `inner=None` = strictly offline.

    Billed calls are paced (`min_interval` seconds between call starts; the
    account's Titan quota is 60 req/min) and retried with exponential backoff
    on throttling only. The cache is flushed atomically every `save_every`
    new vectors so a dead run resumes from what it already paid for.
    `sleep`/`clock` are injectable so tests never really wait.
    """

    def __init__(self, inner=None, path=CACHE_PATH, save_every=25, min_interval=0.0,
                 max_retries=5, base_delay=5.0, sleep=time.sleep, clock=time.monotonic):
        self.inner = inner
        self.save_every = save_every
        self.min_interval = min_interval
        self.max_retries = max_retries
        self.base_delay = base_delay
        self._sleep = sleep
        self._clock = clock
        self._lock = threading.Lock()
        self._next_slot = 0.0
        self.path = Path(path)
        self.vectors = {}
        self.failed = set()  # texts whose billed call gave up; never score these
        self.misses = 0
        if self.path.exists():
            data = np.load(self.path, allow_pickle=False)
            self.vectors = dict(zip(data["texts"].tolist(), data["matrix"]))

    def _pace(self):
        if not self.min_interval:
            return
        with self._lock:
            now = self._clock()
            wait = max(0.0, self._next_slot - now)
            self._next_slot = max(now, self._next_slot) + self.min_interval
        if wait:
            self._sleep(wait)

    def _call(self, text):
        delay = self.base_delay
        for attempt in range(self.max_retries + 1):
            self._pace()
            try:
                return np.asarray(self.inner.embed_query(text), dtype=np.float32)
            except Exception as exc:  # noqa: BLE001
                if "throttl" not in str(exc).lower() or attempt == self.max_retries:
                    self.failed.add(text)
                    raise EmbeddingFailed(str(exc)) from exc
                self._sleep(delay)
                delay = min(delay * 2, 120.0)

    def embed_query(self, text):
        if text in self.vectors:
            return self.vectors[text]
        if self.inner is None:
            raise QueryEmbeddingMissing(text)
        vec = self._call(text)
        with self._lock:
            self.vectors[text] = vec
            self.misses += 1
            if self.save_every and self.misses % self.save_every == 0:
                self.save()
        return vec

    def save(self):
        """Atomic write: temp file then rename, so a kill mid-write can't corrupt the cache."""
        if not self.vectors:
            return
        texts = np.array(list(self.vectors.keys()))
        matrix = np.stack([np.asarray(v, dtype=np.float32) for v in self.vectors.values()])
        tmp = self.path.with_name(self.path.name + ".tmp")
        with open(tmp, "wb") as fh:
            np.savez(fh, texts=texts, matrix=matrix)
        tmp.replace(self.path)


class _StubSummarizer:
    """Stands in for the answer LLM: retrieval_eval never generates answers."""

    model_id = "stub-no-llm"

    def summarize(self, **_):
        return "stub"

    def respond_ungrounded(self, *_a, **_k):
        return "stub"


def score_retrieval(case, evidence_sources, citations):
    """Per-case retrieval scores from the pipeline's retrieved section ids."""
    expected = case.get("expected_sections") or []
    prefix = case.get("expected_citation_prefix", "")
    return {
        "case_id": case["case_id"],
        "query": case["query"],
        "expected_intent": case["expected_intent"],
        "expected_sections": expected,
        "retrieved_sections": list(evidence_sources),
        "section_hit": scoring.section_hit(expected, evidence_sources),
        "section_rank": scoring.section_rank(expected, evidence_sources),
        # the old, coarser signal, for comparison
        "prefix_hit": any(s.startswith(prefix) for s in evidence_sources) if prefix else None,
        "grounded": bool(citations),
    }


def summarize_scores(rows):
    """Per-intent + overall aggregates: section hit rate, prefix hit rate, MRR."""
    groups = defaultdict(list)
    for r in rows:
        groups[r["expected_intent"]].append(r)
        groups["OVERALL"].append(r)
    out = {}
    for name, rs in groups.items():
        n = len(rs)
        out[name] = {
            "n": n,
            "section_hit": sum(r["section_hit"] for r in rs) / n,
            "prefix_hit": sum(bool(r["prefix_hit"]) for r in rs) / n,
            "mrr": sum(1 / r["section_rank"] for r in rs if r["section_rank"]) / n,
            "grounded": sum(r["grounded"] for r in rs) / n,
        }
    return out


def run(sample=None, intents=None, embed_missing=False, workers=1):
    from concurrent.futures import ThreadPoolExecutor

    from agents import ComplianceAgentGraph
    from retriever import Retriever

    dataset = json.loads(DATASET_PATH.read_text())
    if intents:
        dataset = [c for c in dataset if c["expected_intent"] in intents]
    if sample:
        random.seed(20261124)
        dataset = random.sample(dataset, min(sample, len(dataset)))

    inner = None
    if embed_missing:
        from bedrock_embeddings import BedrockEmbedder

        inner = BedrockEmbedder()
    embedder = CachingEmbedder(inner, min_interval=1.0 if embed_missing else 0.0)
    agent = ComplianceAgentGraph(llm=_StubSummarizer(), retriever=Retriever.build(embedder=embedder))

    def one(case):
        res = agent.handle(case["query"])
        return score_retrieval(
            case, [h["source_id"] for h in res.evidence], res.verification["citations"]
        )

    rows, missing = [], []
    try:
        with ThreadPoolExecutor(max_workers=workers if embed_missing else 1) as pool:
            futures = [(c, pool.submit(one, c)) for c in dataset]
            for case, fut in futures:
                try:
                    row = fut.result()
                    if row["query"] in embedder.failed:  # retriever swallowed the failure
                        missing.append(case["case_id"])
                    else:
                        rows.append(row)
                except QueryEmbeddingMissing:
                    missing.append(case["case_id"])
    finally:
        embedder.save()
    return rows, missing, embedder.misses


def print_summary(rows):
    stats = summarize_scores(rows)
    print(f"{'Intent':24s} {'N':>5s} {'Section✓':>9s} {'Prefix✓':>8s} {'MRR':>6s} {'Grounded':>9s}")
    for name in sorted(stats, key=lambda k: (k == "OVERALL", k)):
        s = stats[name]
        print(f"{name:24s} {s['n']:5d} {s['section_hit']:9.1%} {s['prefix_hit']:8.1%} {s['mrr']:6.2f} {s['grounded']:9.1%}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", type=int, default=None)
    ap.add_argument("--intents", default=None)
    ap.add_argument("--embed-missing", action="store_true",
                    help="allow billed Bedrock Titan query embeddings for cache misses (opt-in)")
    args = ap.parse_args()
    rows, missing, billed = run(
        sample=args.sample,
        intents=set(args.intents.split(",")) if args.intents else None,
        embed_missing=args.embed_missing,
    )
    if missing:
        print(f"{len(missing)} cases skipped: query embedding not cached (rerun with --embed-missing).")
    if rows:
        RESULTS_PATH.write_text(json.dumps(rows, indent=2))
        print(f"Scored {len(rows)} cases ({billed} billed query embeddings) -> {RESULTS_PATH}")
        print_summary(rows)
