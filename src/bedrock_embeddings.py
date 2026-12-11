"""langchain_aws wrapper around Amazon Bedrock Titan embeddings.

Stands in for the PGVector/Pinecone/ChromaDB dense-embedding retrieval
described in the original project — this is the real embedding half of
it, routed through AWS Bedrock via langchain_aws (same package family as
bedrock_llm.py) since that's what's available here. Defaults to Titan
Embed Text v2 at 512 dimensions with L2 normalization enabled, which lets
cosine similarity be computed as a plain dot product (see retriever.py).

Mirrors bedrock_llm.py's shape on purpose: lazy client, raises a typed
exception (BedrockEmbeddingUnavailable) on any failure instead of letting
raw boto3/langchain exceptions propagate, same rationale as
BedrockSummarizer/BedrockUnavailable.
"""
import os
import threading
from collections import OrderedDict

from llm_timeouts import boto_config, embedding_timeout
from retry_utils import log_retry, retry_with_backoff

DEFAULT_MODEL_ID = "amazon.titan-embed-text-v2:0"
DEFAULT_REGION = os.environ.get("AWS_REGION", "us-east-1")
DEFAULT_DIMENSIONS = 512


# Query-time throttle retry: longer and gentler than retry_utils' defaults,
# because a throttled account needs seconds to recover, but bounded (a real
# user is waiting). build_embeddings.py (offline) uses the same helper with
# a bigger budget.
THROTTLE_CODES = ("ThrottlingException", "TooManyRequestsException")
THROTTLE_MESSAGES = ("throttling", "too many requests", "rate exceeded")
QUERY_THROTTLE_RETRIES = 4
THROTTLE_BASE_DELAY = 2.0
THROTTLE_MAX_DELAY = 20.0
QUERY_CACHE_SIZE = 256


class BedrockEmbeddingUnavailable(Exception):
    pass


def is_throttling_error(exc) -> bool:
    """True for a Bedrock throttle: a botocore ClientError with a throttling
    code, or (langchain re-wraps these) a message that says so. Also matches
    BedrockEmbeddingUnavailable carrying such a message."""
    code = getattr(exc, "response", {}).get("Error", {}).get("Code") if isinstance(
        getattr(exc, "response", None), dict
    ) else None
    if code in THROTTLE_CODES:
        return True
    msg = str(exc).lower()
    return any(m in msg for m in THROTTLE_MESSAGES) or any(c.lower() in msg for c in THROTTLE_CODES)


def retry_on_throttle(fn, *, label, max_retries=QUERY_THROTTLE_RETRIES,
                      base_delay=THROTTLE_BASE_DELAY, max_delay=THROTTLE_MAX_DELAY):
    """Retries fn() only while it raises a throttling error (jittered
    exponential wait, bounded, each retry logged); anything else, or
    exhaustion, re-raises the original exception."""
    return retry_with_backoff(
        fn,
        max_retries=max_retries,
        base_delay=base_delay,
        max_delay=max_delay,
        retry_if=is_throttling_error,
        on_retry=log_retry(label),
    )


class _QueryCache:
    """Bounded, thread-safe LRU of query vectors keyed on the exact text.
    Stores immutable tuples; callers get a fresh list each time."""

    def __init__(self, maxsize=QUERY_CACHE_SIZE):
        self.maxsize = maxsize
        self._data = OrderedDict()
        self._lock = threading.Lock()

    def get(self, key):
        with self._lock:
            vec = self._data.get(key)
            if vec is not None:
                self._data.move_to_end(key)
            return vec

    def put(self, key, vec):
        with self._lock:
            self._data[key] = vec
            self._data.move_to_end(key)
            while len(self._data) > self.maxsize:
                self._data.popitem(last=False)

    def clear(self):
        with self._lock:
            self._data.clear()

    def __len__(self):
        return len(self._data)


_QUERY_CACHE = _QueryCache()  # shared across embedder instances (Streamlit builds several)


class BedrockEmbedder:
    """Thin facade over langchain_aws.BedrockEmbeddings."""

    def __init__(
        self,
        model_id=DEFAULT_MODEL_ID,
        region=DEFAULT_REGION,
        dimensions=DEFAULT_DIMENSIONS,
    ):
        self.model_id = model_id
        self.region = region
        self.dimensions = dimensions
        self._client = None

    @property
    def client(self):
        if self._client is None:
            from langchain_aws import BedrockEmbeddings  # lazy import

            self._client = BedrockEmbeddings(
                model_id=self.model_id,
                region_name=self.region,
                dimensions=self.dimensions,
                config=boto_config(read_timeout=embedding_timeout()),
                normalize=True,  # lets callers use a dot product as cosine similarity
            )
        return self._client

    def embed_query(self, text: str) -> list[float]:
        """Query-time embedding, called once per live user query (see
        retriever.py) — cached in memory by exact text (LRU, successes only) and retried
        here on throttling errors only (bounded, jittered) since a
        transient failure on this path means a real user is waiting.
        embed_documents below is the batch/offline path and has its own
        separate retry loop in build_embeddings.py; not retried again
        here to avoid doubling up two backoff loops on one failure."""
        key = (self.model_id, self.dimensions, text)
        cached = _QUERY_CACHE.get(key)
        if cached is not None:
            return list(cached)
        client = self.client
        try:
            vec = retry_on_throttle(
                lambda: client.embed_query(text),
                label="BedrockEmbedder.embed_query",
            )
        except Exception as exc:  # noqa: BLE001 - want to degrade gracefully either way
            raise BedrockEmbeddingUnavailable(str(exc)) from exc
        _QUERY_CACHE.put(key, tuple(vec))  # only successes are cached
        return list(vec)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Batch-embeds many texts in one call where the API allows it.

        Used only by build_embeddings.py (the one-time indexing script) —
        query-time embedding always goes through embed_query, one call per
        user query, since there's only ever one query to embed at a time.
        """
        try:
            return self.client.embed_documents(texts)
        except Exception as exc:  # noqa: BLE001
            raise BedrockEmbeddingUnavailable(str(exc)) from exc


if __name__ == "__main__":
    embedder = BedrockEmbedder()
    vec = embedder.embed_query("what is the CTR threshold for a cash deposit")
    print(f"model={embedder.model_id} dims={len(vec)} first5={vec[:5]}")
