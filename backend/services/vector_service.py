"""PostgreSQL + pgvector storage wrapper for CloudDesk.

Replaces local ephemeral ChromaDB so document embeddings survive Render restarts
and deploys permanently inside the existing Neon PostgreSQL database.

Uses Gemini embeddings (gemini-embedding-001, 768-dim) for both documents and
questions, with strict per-user isolation on every query. When running against
SQLite (local unit tests), falls back cleanly to exact in-Python cosine distance.
"""

import math
from typing import Callable, Optional

from sqlalchemy.orm import Session, sessionmaker

from services import db as db_mod
from services.db import Document, DocumentChunk
from services.embedding_service import embedding_service


def _cosine_distance(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 1.0
    return max(0.0, min(2.0, 1.0 - (dot / (na * nb))))


def _location_label(page_number: Optional[int], section_title: Optional[str]) -> str:
    if page_number and page_number > 0:
        return f"Page {page_number}"
    if section_title:
        return f"Section: {section_title}"
    return "Document"


class PgVectorStore:
    """Persistent vector store backed by PostgreSQL + pgvector (document_chunks)."""

    def __init__(
        self,
        session_factory: Optional[Callable[[], Session]] = None,
        embed_documents_fn: Optional[Callable[[list[str]], list[list[float]]]] = None,
        embed_query_fn: Optional[Callable[[str], list[float]]] = None,
    ):
        self._session_factory = session_factory
        self._embed_documents_fn = embed_documents_fn
        self._embed_query_fn = embed_query_fn

    @property
    def is_initialized(self) -> bool:
        return True

    def _get_session(self) -> Session:
        if self._session_factory is not None:
            return self._session_factory()
        engine = db_mod.get_engine()
        return sessionmaker(autocommit=False, autoflush=False, bind=engine)()

    def _embed_docs(self, texts: list[str]) -> list[list[float]]:
        fn = self._embed_documents_fn or embedding_service.embed_documents
        return fn(texts)

    def _embed_query(self, query: str) -> list[float]:
        fn = self._embed_query_fn or embedding_service.embed_query
        return fn(query)

    def add_chunks(self, chunks: list[dict], user_id: str = "", replace_existing: bool = True) -> int:
        """Embed ALL chunks first, then atomically save them in PostgreSQL.

        If embedding fails mid-way, nothing partial is written to the database.
        """
        if not chunks:
            return 0

        texts = [c["text"] for c in chunks]
        vectors = self._embed_docs(texts)
        if len(vectors) != len(chunks):
            raise RuntimeError("Embedding count mismatch; aborting chunk save.")

        document_id = chunks[0]["document_id"]
        with self._get_session() as session:
            try:
                if replace_existing:
                    session.query(DocumentChunk).filter(
                        DocumentChunk.document_id == document_id
                    ).delete(synchronize_session=False)

                for chunk, vec in zip(chunks, vectors):
                    session.add(
                        DocumentChunk(
                            document_id=chunk["document_id"],
                            user_id=str(chunk.get("user_id") or user_id or "") or None,
                            chroma_id=chunk["chroma_id"],
                            chunk_index=int(chunk["chunk_index"]),
                            page_number=chunk.get("page_number"),
                            section_title=(chunk.get("section_title") or None),
                            content_preview=chunk["text"],
                            embedding=vec,
                        )
                    )
                session.commit()
            except Exception:
                session.rollback()
                raise
        return len(chunks)

    def delete_document_chunks(self, document_id: str) -> None:
        """Delete all stored chunks and embeddings for a document."""
        with self._get_session() as session:
            session.query(DocumentChunk).filter(
                DocumentChunk.document_id == document_id
            ).delete(synchronize_session=False)
            session.commit()

    def get_document_chunks(self, document_id: str, user_id: Optional[str] = None) -> list[dict]:
        """Fetch all indexed chunks for a document ordered by chunk_index."""
        with self._get_session() as session:
            query = (
                session.query(DocumentChunk, Document.file_name, Document.file_type)
                .join(Document, Document.id == DocumentChunk.document_id)
                .filter(DocumentChunk.document_id == document_id)
            )
            if user_id:
                query = query.filter(Document.user_id == user_id)
            rows = query.order_by(DocumentChunk.chunk_index.asc()).all()

            return [
                {
                    "chroma_id": ch.chroma_id,
                    "document_id": ch.document_id,
                    "file_name": file_name,
                    "file_type": file_type,
                    "chunk_index": ch.chunk_index,
                    "page_number": ch.page_number,
                    "section_title": ch.section_title or "",
                    "location": _location_label(ch.page_number, ch.section_title),
                    "text": ch.content_preview,
                }
                for ch, file_name, file_type in rows
            ]

    def search_chunks(
        self,
        query: str,
        top_k: int = 8,
        document_ids: Optional[list[str]] = None,
        user_id: Optional[str] = None,
        query_vector: Optional[list[float]] = None,
    ) -> list[dict]:
        """Search indexed chunks by cosine distance using pgvector (or Python on SQLite)."""
        qvec = query_vector if query_vector is not None else self._embed_query(query)

        with self._get_session() as session:
            bind = session.get_bind()
            is_pg = bind is not None and bind.dialect.name == "postgresql"

            if is_pg:
                dist_expr = DocumentChunk.embedding.cosine_distance(qvec).label("distance")
                q = (
                    session.query(
                        DocumentChunk,
                        Document.file_name,
                        Document.file_type,
                        dist_expr,
                    )
                    .join(Document, Document.id == DocumentChunk.document_id)
                    .filter(DocumentChunk.embedding.isnot(None))
                    .filter(Document.status == "ready")
                )
                if user_id:
                    q = q.filter(Document.user_id == user_id)
                if document_ids:
                    q = q.filter(DocumentChunk.document_id.in_(document_ids))

                rows = q.order_by(dist_expr.asc()).limit(top_k).all()
                return [
                    {
                        "chroma_id": ch.chroma_id,
                        "document_id": ch.document_id,
                        "file_name": file_name,
                        "file_type": file_type,
                        "chunk_index": ch.chunk_index,
                        "page_number": ch.page_number,
                        "section_title": ch.section_title or "",
                        "location": _location_label(ch.page_number, ch.section_title),
                        "text": ch.content_preview,
                        "distance": float(distance),
                    }
                    for ch, file_name, file_type, distance in rows
                ]

            # SQLite fallback for local automated unit tests
            q = (
                session.query(DocumentChunk, Document.file_name, Document.file_type)
                .join(Document, Document.id == DocumentChunk.document_id)
                .filter(DocumentChunk.embedding.isnot(None))
                .filter(Document.status == "ready")
            )
            if user_id:
                q = q.filter(Document.user_id == user_id)
            if document_ids:
                q = q.filter(DocumentChunk.document_id.in_(document_ids))

            scored: list[dict] = []
            for ch, file_name, file_type in q.all():
                dist = _cosine_distance(qvec, ch.embedding)
                scored.append(
                    {
                        "chroma_id": ch.chroma_id,
                        "document_id": ch.document_id,
                        "file_name": file_name,
                        "file_type": file_type,
                        "chunk_index": ch.chunk_index,
                        "page_number": ch.page_number,
                        "section_title": ch.section_title or "",
                        "location": _location_label(ch.page_number, ch.section_title),
                        "text": ch.content_preview,
                        "distance": float(dist),
                    }
                )
            scored.sort(key=lambda item: item["distance"])
            return scored[:top_k]

    def search_chunks_balanced(
        self,
        query: str,
        top_k: int = 8,
        per_doc_limit: int = 2,
        document_ids: Optional[list[str]] = None,
        user_id: Optional[str] = None,
        query_vector: Optional[list[float]] = None,
    ) -> list[dict]:
        """Search across documents while preventing one large document from crowding out others."""
        candidate_k = max(top_k * 5, 32)
        candidates = self.search_chunks(
            query=query,
            top_k=candidate_k,
            document_ids=document_ids,
            user_id=user_id,
            query_vector=query_vector,
        )
        if not candidates:
            return []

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

        selected.sort(key=lambda c: c.get("distance", 0.0))
        if len(selected) < top_k:
            overflow.sort(key=lambda c: c.get("distance", 0.0))
            for chunk in overflow:
                selected.append(chunk)
                if len(selected) >= top_k:
                    break

        return selected[:top_k]

    def count(self) -> int:
        """Return total number of embedded chunks stored in PostgreSQL."""
        try:
            with self._get_session() as session:
                return (
                    session.query(DocumentChunk)
                    .filter(DocumentChunk.embedding.isnot(None))
                    .count()
                )
        except Exception:
            return 0


vector_store = PgVectorStore()
