"""Dense RAG retriever: chunk eCFR sections, embed with Amazon Bedrock Titan
embeddings, retrieve by cosine similarity.

Stands in for the PGVector/Pinecone/ChromaDB RAG pipelines described in the
original project — this is the real dense-embedding version of it, not an
approximation. Replaces an earlier TF-IDF implementation (see README's
"Honest limitations" for that fix history): dense embeddings understand
semantic relationships natively (SAR ~ "suspicious activity report", cash ~
currency) without a hand-maintained synonym list, which TF-IDF needed.

The embedding matrix is precomputed offline by build_embeddings.py and
cached to data/embeddings.npz + data/embeddings_meta.json — building a
Retriever here only reads those cached files, no Bedrock call. The one
Bedrock call per `search()` is to embed the query itself; see
bedrock-rag-retrieval skill before changing this file.
"""
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from bedrock_embeddings import BedrockEmbedder
from chunker import structure_chunks

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
KB_PATH = DATA_DIR / "kb.json"
EMBEDDINGS_PATH = DATA_DIR / "embeddings.npz"
META_PATH = DATA_DIR / "embeddings_meta.json"
CHUNK_WORDS = 120
CHUNK_OVERLAP = 30

# Soft ranking adjustments (added to a chunk's similarity ONLY for ordering;
# the score returned in each hit is always the raw cosine similarity, so
# agents.py's MIN_SCORE calibration is unchanged). Small on purpose: enough
# to break near-ties toward the right regulatory domain / away from
# pointer sections, never enough to override a clearly better match.
DOMAIN_BOOST = 0.10
# Large on purpose: measured for "$12,000 cashier's check ... reportable under
# the CTR rules?", the non-bank 31 CFR 1010.330 scores 0.68 vs 0.44 for the
# bank rule 1010.311 (its text is all about "currency"), so a small penalty
# cannot dislodge it. 0.3 pushes it below the bank sections but still lets it
# fill a slot when nothing else matches.
DEMOTE_PENALTY = 0.3
STUB_PENALTY = 0.06
# Generic "scope / applicability / definitions" sections are hubs: their text
# names every topic of the part (21 CFR 11.1 lists records, signatures, FDA
# submissions...), so they embed close to almost any generic query and crowd
# out the operative section. Detected from the section TITLE, not a per-section
# list, and penalized softly for ordering only (like stubs).
SCOPE_PENALTY = 0.10
_SCOPE_TITLE_RE = re.compile(r"^\W*\S+\s+\S+\s+(scope|applicability|(general )?definitions)\b", re.I)
# Weight of the query's chunk-level BM25 score (max-normalized to 0..1 per
# query) added to a chunk's similarity for ORDERING only. Dense embeddings
# blur exact regulatory vocabulary ("risk analysis", "emergency access"):
# measured offline (eval/retrieval_eval.py 1,272 cases + retrieval_harness.py)
# 0.1 lifts HIPAA section-hit 88.3 -> 93.3% and held-out Security-Rule
# recall@3 0.783 -> 0.850; 0.05-0.2 are similar, 0.4 starts to hurt.
LEXICAL_WEIGHT = 0.10

# Cross-reference "see subpart X" pointer sections (10-60 words, no
# substantive rule text). They embed close to generic queries and used to
# eat top-k slots. Explicit list, not a length heuristic, so short real
# sections (e.g. 21 CFR 11.70) are never penalized. Update if kb.json changes.
STUB_SOURCES = frozenset(
    {
        "31 CFR 1010.210",
        "31 CFR 1010.220",
        "31 CFR 1010.310",
        "31 CFR 1010.320",
        "31 CFR 1020.200",
        "31 CFR 1020.400",
    }
)

# Splits after a sentence-ending punctuation mark followed by whitespace.
# CFR prose is heavily sub-clausal (";", ":" introducing a list) as well as
# ".", so all three count as a sentence boundary here — see _chunk_text.
_SENTENCE_BOUNDARY_RE = re.compile(r"(?<=[.;:])\s+")


@dataclass
class Chunk:
    chunk_id: str
    source_id: str
    title: str
    text: str
    # Breadcrumb from the structure-aware chunker ("45 CFR 164.512 — title —
    # (e) Standard: ... > (1) ..."); "" for legacy/word-window chunks.
    heading: str = ""

    @property
    def embed_text(self):
        """What build_embeddings.py embeds (and what a query is matched to)."""
        return f"{self.heading}\n\n{self.text}" if self.heading else f"{self.title}\n\n{self.text}"


_STOPWORDS = frozenset(
    "a an and are as at be by can do does for from has have how if in is it its of on or "
    "that the their this to under what when which who whom with must may shall any".split()
)


def _tokens(text):
    """Lowercased alphanumeric tokens, stopwords dropped, trailing 's' stripped
    (crude plural folding) — for the BM25 half of evidence selection only."""
    return [t.rstrip("s") for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in _STOPWORDS]


def _split_sentences(text):
    return [s for s in _SENTENCE_BOUNDARY_RE.split(text.strip()) if s]


def _chunk_text(text, size=CHUNK_WORDS, overlap=CHUNK_OVERLAP):
    """Pack whole sentences into ~`size`-word windows so a chunk never cuts
    a sentence in half.

    The previous version sliced raw `words[start:start+size]` with no regard
    for sentence boundaries — measured (GitHub issue #1) to silently drop a
    regulation's decisive clause when it happened to fall right after a
    120-word cut (21 CFR 11.100's identity-verification requirement started
    just after one such cut, so the best-scoring chunk never contained it).
    Packing by sentence trades a little precision in chunk size (a chunk can
    run over `size` words if a single sentence is long) for never silently
    truncating mid-sentence.
    """
    sentences = _split_sentences(text)
    if not sentences:
        return
    sentence_words = [s.split() for s in sentences]
    n = len(sentences)
    i = 0
    while i < n:
        chunk_start = i
        current, current_len = [], 0
        while i < n and (current_len == 0 or current_len + len(sentence_words[i]) <= size):
            current.append(sentences[i])
            current_len += len(sentence_words[i])
            i += 1
        yield " ".join(current)
        if i >= n:
            break
        # Overlap: back up by whole sentences until we've covered at least
        # `overlap` words, so the next chunk re-starts a few sentences
        # before this one ended rather than at an arbitrary word offset.
        # Never back up past chunk_start + 1 — a lone sentence longer than
        # `size` words (current_len==0 branch above) would otherwise back
        # up onto itself and loop forever re-yielding the same chunk.
        overlap_words, back = 0, 0
        j = i - 1
        while j > chunk_start and overlap_words < overlap:
            overlap_words += len(sentence_words[j])
            back += 1
            j -= 1
        i -= back


def load_chunks(kb_path=None):
    """Chunk every section. Records with `paragraphs` (parse_ecfr.py output)
    use the structure-aware chunker (chunker.py, with heading breadcrumbs);
    records without fall back to sentence-packed word windows."""
    records = json.loads(Path(kb_path or KB_PATH).read_text())
    chunks = []
    for rec in records:
        if rec.get("paragraphs"):
            pieces = structure_chunks(rec)
        else:
            pieces = (("", p) for p in _chunk_text(rec["text"]))
        for i, (heading, piece) in enumerate(pieces):
            chunks.append(
                Chunk(
                    chunk_id=f"{rec['id']}#{i}",
                    source_id=rec["id"],
                    title=rec["title"],
                    text=piece,
                    heading=heading,
                )
            )
    return chunks


class Retriever:
    """Dense-embedding retrieval with per-section de-duplication.

    `search()` returns at most one chunk per section, ranked by that
    section's best-scoring chunk — without that, a single long section
    split into many overlapping chunks could occupy every `top_k` slot
    and crowd out shorter, more on-point sections (same reasoning as the
    old TF-IDF retriever had, independent of how similarity is computed).
    """

    def __init__(self, chunks, matrix, embedder: BedrockEmbedder):
        self.chunks = chunks
        self.matrix = matrix  # shape (n_chunks, dims), L2-normalized rows
        self.embedder = embedder
        # [lo, hi) chunk range of each section (chunks are stored in
        # per-section order), for _evidence_text.
        self._range = {}
        for i, c in enumerate(chunks):
            lo, _ = self._range.get(c.source_id, (i, i))
            self._range[c.source_id] = (lo, i + 1)
        # BM25 statistics over all chunks (pure code, no embedding call).
        self._toks = [_tokens(c.text) for c in chunks]
        df = {}
        for toks in self._toks:
            for w in set(toks):
                df[w] = df.get(w, 0) + 1
        n = max(len(chunks), 1)
        self._idf = {w: math.log(1 + (n - d + 0.5) / (d + 0.5)) for w, d in df.items()}
        self._avg_len = (sum(len(t) for t in self._toks) / n) or 1.0
        # Inverted index of per-term BM25 contributions, for search()'s lexical term.
        k1, b = 1.2, 0.75
        self._postings = {}
        for i, toks in enumerate(self._toks):
            tf = {}
            for w in toks:
                tf[w] = tf.get(w, 0) + 1
            for w, f in tf.items():
                weight = self._idf[w] * f * (k1 + 1) / (f + k1 * (1 - b + b * len(toks) / self._avg_len))
                self._postings.setdefault(w, []).append((i, weight))
        self._stub_adj = np.array(
            [
                -STUB_PENALTY
                if c.source_id in STUB_SOURCES
                else -SCOPE_PENALTY
                if _SCOPE_TITLE_RE.match(c.title)
                else 0.0
                for c in chunks
            ],
            dtype=np.float32,
        )

    @classmethod
    def build(cls, embedder: BedrockEmbedder = None, data_dir=None):
        if data_dir:
            data_dir = Path(data_dir)
            embeddings_path, meta_path = data_dir / EMBEDDINGS_PATH.name, data_dir / META_PATH.name
        else:
            data_dir, embeddings_path, meta_path = DATA_DIR, EMBEDDINGS_PATH, META_PATH
        if not embeddings_path.exists() or not meta_path.exists():
            raise FileNotFoundError(
                f"{EMBEDDINGS_PATH.name} / {META_PATH.name} not found in "
                f"{data_dir} — run `python3 src/build_embeddings.py` first "
                "to build the dense index from data/kb.json."
            )
        meta = json.loads(meta_path.read_text())
        chunks = [Chunk(**m) for m in meta]
        matrix = np.load(embeddings_path)["matrix"]
        if matrix.shape[0] != len(chunks):
            raise ValueError(
                f"{EMBEDDINGS_PATH.name} has {matrix.shape[0]} vectors but "
                f"{META_PATH.name} has {len(chunks)} chunks — they must "
                "match. Rebuild both together with build_embeddings.py."
            )
        return cls(chunks, matrix, embedder or BedrockEmbedder())

    def _text_with_neighbors(self, idx):
        """Best-scoring chunk's text, plus its immediate same-section
        neighbor chunks (one before, one after, if they exist) for extra
        context — bounded growth: at most 2 extra ~CHUNK_WORDS-word chunks
        per hit, regardless of how long the section itself is.

        GitHub issue #1's deeper finding: `search()` returns only a
        section's single best-scoring chunk, so a decisive clause can live
        in a *different*, lower-scoring chunk of the same section and
        never reach the LLM — confirmed for 21 CFR 11.100, where the
        identity-verification clause lives in the chunk right before the
        one that scores best for a signature-validation query. Since
        `self.chunks` preserves load_chunks()'s per-section sequential
        order (see build_embeddings.py — embeddings/meta are written in
        that same order), the chunk immediately before/after the best one
        is usually the next most relevant content in that section. This
        is deliberately NOT "give the whole section" (tried before,
        reverted for not generalizing, and unbounded for a 5,000+ word
        section) — it's a small, fixed-size expansion either way.
        """
        c = self.chunks[idx]
        parts = [c.text]
        has_prev = idx > 0 and self.chunks[idx - 1].source_id == c.source_id
        if has_prev:
            parts.insert(0, self.chunks[idx - 1].text)
        if idx < len(self.chunks) - 1 and self.chunks[idx + 1].source_id == c.source_id:
            parts.append(self.chunks[idx + 1].text)
        # Large section: the best chunk and its neighbors can be far from
        # the section's opening, which usually carries the applicability /
        # threshold clause (e.g. 31 CFR 1020.410's $3,000 funds-transfer
        # rule is in chunk #0). Prepend that leading chunk too — one more
        # fixed-size chunk, still bounded (at most 3 extra per hit), no new
        # embedding call and no re-embedding (uses the existing chunk order).
        first = self._range[c.source_id][0]
        if first < idx - 1:
            parts.insert(0, self.chunks[first].text)
        return " ".join(parts)

    def _lexical(self, query):
        """BM25 of `query` against every chunk, scaled so the best chunk is 1."""
        out = np.zeros(len(self.chunks), dtype=np.float32)
        for w in set(_tokens(query)):
            for i, weight in self._postings.get(w, ()):
                out[i] += weight
        top = out.max() if len(out) else 0.0
        return out / top if top > 0 else out

    def _bm25(self, qtoks, idx, k1=1.2, b=0.75):
        toks = self._toks[idx]
        if not toks:
            return 0.0
        tf = {}
        for w in toks:
            tf[w] = tf.get(w, 0) + 1
        score = 0.0
        for w in set(qtoks):
            f = tf.get(w)
            if f:
                score += self._idf.get(w, 0.0) * f * (k1 + 1) / (f + k1 * (1 - b + b * len(toks) / self._avg_len))
        return score

    def _evidence_text(self, idx, query, sims):
        """Evidence for one hit: the section's leading chunk plus its top-3
        chunks by (dense similarity + BM25 of the query), each min-max
        normalized within the section, in document order — at most 4 chunks
        per hit, like `_text_with_neighbors`.

        Why not just best chunk +/- 1 neighbour (GitHub issue #15): in a large
        section (45 CFR 164.512 is ~100 chunks) the decisive paragraph is
        often not adjacent to the single best-scoring chunk, and the lexical
        signal pulls it in ("satisfactory assurance" for a subpoena query).
        Measured offline (eval/retrieval_harness.py, hand-written queries,
        paragraph-in-evidence metric): 10/12 -> 12/12 on the dev set and 15/20
        -> 16/20 on held-out, no section-ranking change, no regression on the
        33-query regress set. The leading chunk keeps the applicability /
        threshold clause (31 CFR 1020.410's $3,000 rule is in chunk #0).
        """
        lo, hi = self._range[self.chunks[idx].source_id]
        qtoks = _tokens(query)
        dense = np.asarray(sims[lo:hi], dtype=np.float64)
        lex = np.array([self._bm25(qtoks, i) for i in range(lo, hi)])

        def norm(x):
            span = x.max() - x.min()
            return (x - x.min()) / span if span > 0 else np.zeros_like(x)

        fused = norm(dense) + norm(lex)
        keep = set(np.argsort(-fused, kind="stable")[:3].tolist())
        keep.add(0)  # leading chunk
        return " ".join(self.chunks[lo + j].text for j in sorted(keep))

    def search(self, query, top_k=3, prefer=(), demote=()):
        """`prefer`/`demote`: tuples of source_id prefixes (e.g. "45 CFR")
        that get a small soft boost/penalty for RANKING only — never a
        filter, and the returned `score` stays the raw cosine similarity.
        Known pointer-stub sections (STUB_SOURCES) are always penalized.
        """
        if not query or not query.strip():
            return []  # short-circuit: don't spend a Bedrock call on nothing
        query_vec = np.asarray(self.embedder.embed_query(query), dtype=np.float32)
        sims = self.matrix @ query_vec  # dot product == cosine sim (both L2-normalized)
        adjusted = sims + self._stub_adj + LEXICAL_WEIGHT * self._lexical(query)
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
        ranked = np.argsort(adjusted)[::-1]
        seen_sources = set()
        results = []
        for idx in ranked:
            if len(results) >= top_k:
                break
            score = float(sims[idx])
            if score <= 0:
                continue
            c = self.chunks[idx]
            if c.source_id in seen_sources:
                continue
            seen_sources.add(c.source_id)
            results.append(
                {
                    "chunk_id": c.chunk_id,
                    "source_id": c.source_id,
                    "title": c.title,
                    "text": self._evidence_text(idx, query, sims),
                    "score": score,
                }
            )
        return results


if __name__ == "__main__":
    r = Retriever.build()
    for hit in r.search("suspicious activity report filing deadline for banks"):
        print(f"[{hit['score']:.3f}] {hit['source_id']} — {hit['title']}")
        print("   ", hit["text"][:160], "...")
