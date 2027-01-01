"""Gemini embeddings service for CloudDesk (gemini-embedding-001, 768 dimensions).

Uses the Google Gemini API so zero local ML model weights are loaded into RAM
(fits easily inside Render's 512 MB free tier). Includes batching and exponential
backoff for Gemini rate limits (429 / RESOURCE_EXHAUSTED).
"""

import logging
import math
import os
from pathlib import Path
import time
from typing import Callable, Optional

from dotenv import load_dotenv

logger = logging.getLogger("clouddesk.embeddings")

ENV_PATH = Path(__file__).resolve().parent.parent / ".env"
load_dotenv(ENV_PATH)

DEFAULT_EMBEDDING_MODEL = "gemini-embedding-001"
EMBEDDING_DIM = 768
DEFAULT_BATCH_SIZE = 20
DEFAULT_MAX_RETRIES = 5
DEFAULT_BASE_DELAY_SECONDS = 2.0
DEFAULT_TIMEOUT_MS = 25000


class GeminiEmbeddingError(RuntimeError):
    """Raised when Gemini embedding generation fails after retries."""


def normalize_vector(vec: list[float]) -> list[float]:
    """L2-normalize a vector so cosine distance stays consistent."""
    norm = math.sqrt(sum(v * v for v in vec))
    if norm > 0.0:
        return [v / norm for v in vec]
    return list(vec)


def _is_retryable(exc: Exception) -> bool:
    msg = str(exc).upper()
    return any(
        token in msg
        for token in (
            "429",
            "RESOURCE_EXHAUSTED",
            "RATE_LIMIT",
            "RATE LIMIT",
            "QUOTA",
            "503",
            "504",
            "UNAVAILABLE",
            "DEADLINE_EXCEEDED",
            "TIMEOUT",
        )
    )


class GeminiEmbeddingService:
    """Lazy-initialized Gemini embedding client with batching & rate-limit backoff."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        dim: int = EMBEDDING_DIM,
        batch_size: int = DEFAULT_BATCH_SIZE,
        max_retries: int = DEFAULT_MAX_RETRIES,
        base_delay: float = DEFAULT_BASE_DELAY_SECONDS,
        sleep_fn: Callable[[float], None] = time.sleep,
    ):
        self.api_key = api_key if api_key is not None else os.getenv("GEMINI_API_KEY", "")
        self.model = model or os.getenv("GEMINI_EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL)
        self.dim = dim
        self.batch_size = batch_size
        self.max_retries = max_retries
        self.base_delay = base_delay
        self._sleep = sleep_fn
        self._client = None

    def _get_client(self):
        if not self.api_key or self.api_key == "your_gemini_api_key_here":
            raise GeminiEmbeddingError(
                "GEMINI_API_KEY is not configured. Add it to backend/.env or Render environment variables."
            )
        if self._client is None:
            from google import genai
            from google.genai import types

            self._client = genai.Client(
                api_key=self.api_key,
                http_options=types.HttpOptions(timeout=DEFAULT_TIMEOUT_MS),
            )
        return self._client

    def _embed_batch_with_retry(self, texts: list[str], task_type: str) -> list[list[float]]:
        from google.genai import types

        client = self._get_client()
        config = types.EmbedContentConfig(
            output_dimensionality=self.dim,
            task_type=task_type,
        )

        last_err: Optional[Exception] = None
        for attempt in range(self.max_retries + 1):
            t0 = time.perf_counter()
            try:
                res = client.models.embed_content(
                    model=self.model,
                    contents=texts,
                    config=config,
                )
                vectors = [normalize_vector(list(emb.values)) for emb in res.embeddings]
                if len(vectors) != len(texts):
                    raise GeminiEmbeddingError(
                        f"Expected {len(texts)} embeddings from Gemini, got {len(vectors)}."
                    )
                logger.info(
                    "gemini_embed task=%s batch=%d ms=%.1f",
                    task_type,
                    len(texts),
                    (time.perf_counter() - t0) * 1000,
                )
                return vectors
            except Exception as exc:
                last_err = exc
                if attempt < self.max_retries and _is_retryable(exc):
                    delay = self.base_delay * (2 ** attempt)
                    logger.warning(
                        "gemini_embed_retry attempt=%d/%d delay=%.1fs err=%s",
                        attempt + 1,
                        self.max_retries,
                        delay,
                        type(exc).__name__,
                    )
                    self._sleep(delay)
                    continue
                raise GeminiEmbeddingError(
                    f"Gemini embedding failed ({type(exc).__name__}): {exc}"
                ) from exc

        raise GeminiEmbeddingError(f"Gemini embedding failed after retries: {last_err}")

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed document chunks in rate-limit-friendly batches using RETRIEVAL_DOCUMENT."""
        if not texts:
            return []
        all_vectors: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            batch = texts[start : start + self.batch_size]
            vectors = self._embed_batch_with_retry(batch, task_type="RETRIEVAL_DOCUMENT")
            all_vectors.extend(vectors)
            # Gentle pause between multi-batch uploads to avoid triggering burst 429s
            if start + self.batch_size < len(texts):
                self._sleep(0.25)
        return all_vectors

    def embed_query(self, query: str) -> list[float]:
        """Embed a single search question using RETRIEVAL_QUERY."""
        vectors = self._embed_batch_with_retry([query], task_type="RETRIEVAL_QUERY")
        return vectors[0]


embedding_service = GeminiEmbeddingService()
