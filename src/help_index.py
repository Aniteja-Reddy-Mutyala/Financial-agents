"""Small dense index over the how-to docs in data/help/ -- the Help agent's
retrieval half. Completely separate from the regulatory index: its own docs
(data/help/*.md), its own cache (data/help_embeddings.npz +
data/help_embeddings_meta.json), and nothing here imports or touches
Retriever, data/kb.json or data/embeddings.npz. It reuses only the generic
pieces: the Chunk dataclass, BedrockEmbedder, and build_embeddings'
throttle-aware `_embed_with_backoff`.

Same two-stage shape as the regulatory pipeline: `build_help_index()` is the
offline billed step (a handful of Titan calls, one per doc), and
`HelpIndex.search()` costs exactly one query embedding. Every failure mode
(files missing, stale vs. the docs, embedder down) raises
HelpIndexUnavailable so help_agent.py can degrade to a static answer.

Each doc is one chunk: the docs are 150-300 words, far under the regulatory
chunk size, and a "how do I X" query is about the whole doc.

Build: python3 src/help_index.py   (real, billed Bedrock call; ~8 docs)
"""
import json
import re
from pathlib import Path

import numpy as np

from bedrock_embeddings import BedrockEmbedder, BedrockEmbeddingUnavailable
from retriever import Chunk

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
HELP_DIR = DATA_DIR / "help"
HELP_EMBEDDINGS_PATH = DATA_DIR / "help_embeddings.npz"
HELP_META_PATH = DATA_DIR / "help_embeddings_meta.json"


class HelpIndexUnavailable(Exception):
    """Index files missing/corrupt/stale, or the query embedder failed."""


def load_help_chunks(help_dir=None) -> list:
    """One Chunk per data/help/*.md (sorted by file name). source_id is the
    file stem ("case", "email", "overview"...), title the first '# ' line."""
    chunks = []
    for path in sorted(Path(help_dir or HELP_DIR).glob("*.md")):
        text = path.read_text().strip()
        m = re.match(r"#\s*(.+)", text)
        title = m.group(1).strip() if m else path.stem
        body = text[m.end():].strip() if m else text
        chunks.append(Chunk(chunk_id=f"{path.stem}#0", source_id=path.stem, title=title, text=body))
    return chunks


def build_help_index(embedder=None, help_dir=None, embeddings_path=None, meta_path=None) -> int:
    """Embed every help doc and write the cache. Returns the doc count.
    Sequential on purpose: ~8 tiny calls, no concurrency/checkpointing needed."""
    from build_embeddings import _embed_with_backoff  # lazy: keeps imports light

    embedder = embedder or BedrockEmbedder()
    chunks = load_help_chunks(help_dir)
    if not chunks:
        raise HelpIndexUnavailable("no help docs found to index")
    matrix = np.array([_embed_with_backoff(embedder, c.embed_text) for c in chunks], dtype=np.float32)
    meta = [{"chunk_id": c.chunk_id, "source_id": c.source_id, "title": c.title, "text": c.text} for c in chunks]
    embeddings_path = Path(embeddings_path or HELP_EMBEDDINGS_PATH)
    meta_path = Path(meta_path or HELP_META_PATH)
    embeddings_path.parent.mkdir(exist_ok=True)
    np.savez_compressed(embeddings_path, matrix=matrix)
    meta_path.write_text(json.dumps(meta))
    return len(chunks)


class HelpIndex:
    """Lazy: files are read on first search(), never at construction."""

    def __init__(self, embedder=None, help_dir=None, embeddings_path=None, meta_path=None):
        self.embedder = embedder
        self.help_dir = help_dir
        self.embeddings_path = Path(embeddings_path or HELP_EMBEDDINGS_PATH)
        self.meta_path = Path(meta_path or HELP_META_PATH)
        self._matrix = None
        self._meta = None

    def _load(self):
        if self._matrix is not None:
            return
        try:
            matrix = np.load(self.embeddings_path)["matrix"]
            meta = json.loads(self.meta_path.read_text())
        except Exception as exc:  # noqa: BLE001 - missing/corrupt cache all degrade the same way
            raise HelpIndexUnavailable(f"help index not built or unreadable ({type(exc).__name__}); run python3 src/help_index.py") from exc
        if matrix.ndim != 2 or matrix.shape[0] != len(meta):
            raise HelpIndexUnavailable("help index is inconsistent (matrix/meta size mismatch); rebuild it")
        # Stale check: the cache must describe exactly the current docs.
        current = {c.chunk_id: c.text for c in load_help_chunks(self.help_dir)}
        if current != {m["chunk_id"]: m["text"] for m in meta}:
            raise HelpIndexUnavailable("help docs changed since the index was built; rebuild it")
        self._matrix, self._meta = matrix, meta

    def search(self, query: str, top_k: int = 3) -> list:
        """[{source_id, title, text, score}] best first; [] for a blank query."""
        if not (query or "").strip() or top_k <= 0:
            return []
        self._load()
        if self.embedder is None:
            self.embedder = BedrockEmbedder()
        try:
            qvec = np.array(self.embedder.embed_query(query), dtype=np.float32)
        except BedrockEmbeddingUnavailable as exc:
            raise HelpIndexUnavailable(f"query embedding failed: {exc}") from exc
        except Exception as exc:  # noqa: BLE001
            raise HelpIndexUnavailable(f"query embedding failed ({type(exc).__name__})") from exc
        if qvec.shape[0] != self._matrix.shape[1]:
            raise HelpIndexUnavailable("query/index dimension mismatch; rebuild the help index")
        norm = np.linalg.norm(qvec)
        sims = self._matrix @ (qvec / norm if norm else qvec)
        order = np.argsort(-sims)[:top_k]
        return [
            {"source_id": self._meta[i]["source_id"], "title": self._meta[i]["title"],
             "text": self._meta[i]["text"], "score": float(sims[i])}
            for i in order
        ]


if __name__ == "__main__":
    print(f"Embedded {build_help_index()} help docs -> {HELP_EMBEDDINGS_PATH}")
