"""ChromaDB vector storage wrapper for CloudDesk.

Uses a local persistent folder (backend/chroma_data/) with a single collection
named 'clouddesk_chunks'.

By default, uses a lightweight pure-Python EmbeddingFunction (feature hashing
with word tokens and character n-grams) so ChromaDB works reliably offline and
on Windows machines where native Rust tokenizer DLLs may be blocked. In Phase 4+
you can swap in Gemini embeddings by passing a different embedding_function.
"""

import hashlib
import math
from pathlib import Path
import re
from typing import Any, Optional

COLLECTION_NAME = "clouddesk_chunks"
DEFAULT_CHROMA_DIR = Path(__file__).resolve().parent.parent / "chroma_data"
EMBEDDING_DIM = 384

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "do", "for", "from",
    "has", "have", "how", "in", "is", "it", "of", "on", "or", "that", "the",
    "this", "to", "was", "what", "when", "where", "which", "who", "will", "with",
}


class LocalTextEmbeddingFunction:
    """Pure-Python deterministic embedding using word + character n-gram hashing."""

    def __init__(self, dim: int = EMBEDDING_DIM):
        self.dim = dim

    @staticmethod
    def name() -> str:
        return "clouddesk_local_hash"

    def get_config(self) -> dict:
        return {"dim": self.dim}

    @staticmethod
    def build_from_config(config: dict) -> "LocalTextEmbeddingFunction":
        return LocalTextEmbeddingFunction(dim=int(config.get("dim", EMBEDDING_DIM)))

    def _embed_one(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        raw_tokens = _TOKEN_RE.findall(text.lower())
        tokens = [t for t in raw_tokens if t not in _STOPWORDS] or raw_tokens

        features: list[tuple[str, float]] = []
        for tok in tokens:
            # Word unigrams carry stronger semantic weight
            features.append((f"w:{tok}", 2.0))
            # Short character n-grams help match plural/tense variants
            if len(tok) >= 4:
                for i in range(len(tok) - 2):
                    features.append((f"c:{tok[i:i+3]}", 0.5))

        for feat, weight in features:
            digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
            idx = int.from_bytes(digest[:4], "little") % self.dim
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            vec[idx] += sign * weight

        norm = math.sqrt(sum(v * v for v in vec))
        if norm > 0.0:
            vec = [v / norm for v in vec]
        return vec

    def __call__(self, input: list[str]) -> list[list[float]]:
        return [self._embed_one(doc) for doc in input]

    def embed_query(self, input: list[str]) -> list[list[float]]:
        """Embed query text using the exact same method as documents (required by ChromaDB 1.5.9)."""
        return self.__call__(input)

    def embed_with_retries(self, input: list[str], **_retry_kwargs: Any) -> list[list[float]]:
        return self.__call__(input)

    def default_space(self) -> str:
        return "cosine"

    def supported_spaces(self) -> list[str]:
        return ["cosine", "l2", "ip"]

    def validate_config_update(self, old_config: dict, new_config: dict) -> None:
        return

    @staticmethod
    def validate_config(config: dict) -> None:
        return

    def is_legacy(self) -> bool:
        return False


class VectorStore:
    """Simple wrapper around a persistent ChromaDB collection (lazy-loaded)."""

    def __init__(
        self,
        persist_dir: Path = DEFAULT_CHROMA_DIR,
        collection_name: str = COLLECTION_NAME,
        embedding_function: Optional[Any] = None,
    ):
        self.persist_dir = Path(persist_dir)
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self.collection_name = collection_name
        self.embedding_function = embedding_function or LocalTextEmbeddingFunction()
        self.client = None
        self._collection = None

    @property
    def is_initialized(self) -> bool:
        return self._collection is not None

    @property
    def collection(self):
        if self._collection is None:
            # Lazy-import chromadb so server startup and login stay fast
            import chromadb

            self.client = chromadb.PersistentClient(path=str(self.persist_dir))
            self._collection = self.client.get_or_create_collection(
                name=self.collection_name,
                metadata={"hnsw:space": "cosine"},
                embedding_function=self.embedding_function,
            )
        return self._collection

    def add_chunks(self, chunks: list[dict], user_id: str = "") -> None:
        """Store chunk texts, IDs, and citation metadata in ChromaDB."""
        if not chunks:
            return

        ids = [chunk["chroma_id"] for chunk in chunks]
        documents = [chunk["text"] for chunk in chunks]
        metadatas = [
            {
                "user_id": str(chunk.get("user_id", user_id) or ""),
                "document_id": chunk["document_id"],
                "file_name": chunk["file_name"],
                "file_type": chunk["file_type"],
                "chunk_index": int(chunk["chunk_index"]),
                # ChromaDB metadata does not allow None, so use 0 for DOCX page_number
                "page_number": int(chunk["page_number"]) if chunk["page_number"] is not None else 0,
                "section_title": str(chunk["section_title"] or ""),
                "location": chunk["location"],
            }
            for chunk in chunks
        ]

        self.collection.upsert(ids=ids, documents=documents, metadatas=metadatas)

    def delete_document_chunks(self, document_id: str) -> None:
        """Delete all vectors belonging to a specific document."""
        self.collection.delete(where={"document_id": document_id})

    def get_document_chunks(self, document_id: str, user_id: Optional[str] = None) -> list[dict]:
        """Fetch all chunks for a document ordered by chunk_index."""
        where_filter: dict = {"document_id": document_id}
        if user_id:
            where_filter = {"$and": [{"document_id": document_id}, {"user_id": user_id}]}

        result = self.collection.get(
            where=where_filter,
            include=["documents", "metadatas"],
        )

        items: list[dict] = []
        ids = result.get("ids") or []
        docs = result.get("documents") or []
        metas = result.get("metadatas") or []

        for chroma_id, text, meta in zip(ids, docs, metas):
            items.append(
                {
                    "chroma_id": chroma_id,
                    "document_id": meta["document_id"],
                    "file_name": meta["file_name"],
                    "file_type": meta["file_type"],
                    "chunk_index": meta["chunk_index"],
                    "page_number": meta["page_number"] if meta["page_number"] > 0 else None,
                    "section_title": meta["section_title"],
                    "location": meta["location"],
                    "text": text,
                }
            )

        items.sort(key=lambda c: c["chunk_index"])
        return items

    def search_chunks(
        self,
        query: str,
        top_k: int = 5,
        document_ids: Optional[list[str]] = None,
        user_id: Optional[str] = None,
    ) -> list[dict]:
        """Search ChromaDB for chunks most relevant to the query."""
        total = self.collection.count()
        if total == 0:
            return []

        clauses: list[dict] = []
        if user_id:
            clauses.append({"user_id": user_id})
        if document_ids:
            if len(document_ids) == 1:
                clauses.append({"document_id": document_ids[0]})
            else:
                clauses.append({"document_id": {"$in": document_ids}})

        where_filter = None
        if len(clauses) == 1:
            where_filter = clauses[0]
        elif len(clauses) > 1:
            where_filter = {"$and": clauses}

        n_results = min(top_k, total)
        query_kwargs = {
            "query_texts": [query],
            "n_results": n_results,
            "include": ["documents", "metadatas", "distances"],
        }
        if where_filter:
            query_kwargs["where"] = where_filter

        result = self.collection.query(**query_kwargs)

        ids = (result.get("ids") or [[]])[0]
        docs = (result.get("documents") or [[]])[0]
        metas = (result.get("metadatas") or [[]])[0]
        distances = (result.get("distances") or [[]])[0]

        matches: list[dict] = []
        for chroma_id, text, meta, distance in zip(ids, docs, metas, distances):
            matches.append(
                {
                    "chroma_id": chroma_id,
                    "document_id": meta["document_id"],
                    "file_name": meta["file_name"],
                    "file_type": meta["file_type"],
                    "chunk_index": meta["chunk_index"],
                    "page_number": meta["page_number"] if meta["page_number"] > 0 else None,
                    "section_title": meta["section_title"],
                    "location": meta["location"],
                    "text": text,
                    "distance": float(distance),
                }
            )

        return matches

    def search_chunks_balanced(
        self,
        query: str,
        top_k: int = 8,
        per_doc_limit: int = 2,
        document_ids: Optional[list[str]] = None,
        user_id: Optional[str] = None,
    ) -> list[dict]:
        """Search across documents while preventing one large document from crowding out others.

        Over-fetches candidate chunks, keeps up to ``per_doc_limit`` best chunks per
        document in the first pass, then fills any remaining slots up to ``top_k``
        with the next-best chunks overall.
        """
        total = self.collection.count()
        if total == 0:
            return []

        candidate_k = min(max(top_k * 4, 24), total)
        candidates = self.search_chunks(
            query=query,
            top_k=candidate_k,
            document_ids=document_ids,
            user_id=user_id,
        )
        if not candidates:
            return []

        # Candidates are already ordered by distance (lowest / best first)
        selected: list[dict] = []
        overflow: list[dict] = []
        per_doc_counts: dict[str, int] = {}

        for chunk in candidates:
            doc_id = chunk["document_id"]
            count = per_doc_counts.get(doc_id, 0)
            if count < per_doc_limit:
                selected.append(chunk)
                per_doc_counts[doc_id] = count + 1
            else:
                overflow.append(chunk)

            if len(selected) >= top_k:
                break

        # Keep balanced first-pass chunks ahead of overflow so one large document
        # never pushes other relevant documents down out of the top slots.
        selected.sort(key=lambda c: c.get("distance", 0.0))
        if len(selected) < top_k:
            overflow.sort(key=lambda c: c.get("distance", 0.0))
            for chunk in overflow:
                selected.append(chunk)
                if len(selected) >= top_k:
                    break

        return selected

    def count(self) -> int:
        """Return total number of stored chunks."""
        return self.collection.count()


vector_store = VectorStore()
