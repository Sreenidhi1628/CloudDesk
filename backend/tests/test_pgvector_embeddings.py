"""Tests for pgvector persistence, Gemini embedding rate-limit retries, and CloudDesk.pdf retrieval."""

from pathlib import Path
import sys

import pytest

BACKEND_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND_DIR))

from conftest import fake_embed_one, make_test_db_and_store
from services import db as db_mod
from services.embedding_service import GeminiEmbeddingError, GeminiEmbeddingService
from services.vector_service import PgVectorStore


def test_gemini_embedding_retries_on_429_rate_limit(monkeypatch):
    attempts = {"count": 0}
    sleeps: list[float] = []

    class FakeEmb:
        def __init__(self, vals):
            self.values = vals

    class FakeResp:
        def __init__(self, vals_list):
            self.embeddings = [FakeEmb(v) for v in vals_list]

    class FakeModels:
        def embed_content(self, model, contents, config):
            attempts["count"] += 1
            if attempts["count"] <= 2:
                raise RuntimeError("429 RESOURCE_EXHAUSTED: rate limit exceeded")
            return FakeResp([[1.0, 0.0, 0.0] for _ in contents])

    class FakeClient:
        models = FakeModels()

    svc = GeminiEmbeddingService(
        api_key="dummy-key",
        batch_size=2,
        max_retries=4,
        base_delay=0.1,
        sleep_fn=lambda d: sleeps.append(d),
    )
    monkeypatch.setattr(svc, "_get_client", lambda: FakeClient())

    vectors = svc.embed_documents(["chunk 1", "chunk 2", "chunk 3"])
    assert len(vectors) == 3
    assert attempts["count"] == 4  # 2 retries on batch 1 + success + batch 2
    assert len(sleeps) >= 2


def test_failed_embedding_saves_zero_partial_chunks(tmp_path: Path):
    SessionLocal, _ = make_test_db_and_store(tmp_path, "atomic.db")
    with SessionLocal() as s:
        s.add(db_mod.User(id="u1", email="u1@example.com", password_hash="$2b$12$x", full_name="U1"))
        s.add(db_mod.Document(id="d1", user_id="u1", file_name="a.pdf", file_type="pdf", file_size_bytes=10, status="processing"))
        s.commit()

    def failing_embed(_texts):
        raise GeminiEmbeddingError("429 quota exceeded")

    store = PgVectorStore(session_factory=SessionLocal, embed_documents_fn=failing_embed)
    with pytest.raises(GeminiEmbeddingError):
        store.add_chunks(
            [
                {
                    "chroma_id": "d1_0",
                    "document_id": "d1",
                    "file_name": "a.pdf",
                    "file_type": "pdf",
                    "chunk_index": 0,
                    "page_number": 1,
                    "section_title": "",
                    "location": "Page 1",
                    "text": "Sample text.",
                }
            ],
            user_id="u1",
        )
    assert store.count() == 0


def test_clouddesk_pdf_found_even_with_larger_documents(tmp_path: Path):
    """'What problem does CloudDesk solve?' must match CloudDesk.pdf even with a huge second PDF."""
    SessionLocal, store = make_test_db_and_store(tmp_path, "clouddesk.db")
    with SessionLocal() as s:
        s.add(db_mod.User(id="u1", email="u1@example.com", password_hash="$2b$12$x", full_name="U1"))
        s.add(db_mod.Document(id="small", user_id="u1", file_name="CloudDesk.pdf", file_type="pdf", file_size_bytes=500, status="ready"))
        s.add(db_mod.Document(id="large", user_id="u1", file_name="BigReport.pdf", file_type="pdf", file_size_bytes=900000, status="ready"))
        s.commit()

    store.add_chunks(
        [
            {
                "chroma_id": "small_0",
                "document_id": "small",
                "file_name": "CloudDesk.pdf",
                "file_type": "pdf",
                "chunk_index": 0,
                "page_number": 2,
                "section_title": "",
                "location": "Page 2",
                "text": "Problem Statement: CloudDesk solves the problem of scattered PDF and DOCX files with grounded AI search and citations.",
            }
        ],
        user_id="u1",
    )
    large_chunks = [
        {
            "chroma_id": f"large_{i}",
            "document_id": "large",
            "file_name": "BigReport.pdf",
            "file_type": "pdf",
            "chunk_index": i,
            "page_number": i + 1,
            "section_title": "",
            "location": f"Page {i + 1}",
            "text": f"Quarterly financial summary section {i + 1}: CloudDesk platform revenue and operating expenses.",
        }
        for i in range(15)
    ]
    store.add_chunks(large_chunks, user_id="u1")

    results = store.search_chunks_balanced(
        query="What problem does CloudDesk solve?",
        top_k=6,
        per_doc_limit=2,
        user_id="u1",
    )
    assert any(r["file_name"] == "CloudDesk.pdf" and r["location"] == "Page 2" for r in results)
    assert results[0]["file_name"] == "CloudDesk.pdf"


def test_real_live_gemini_embeddings_roundtrip(tmp_path: Path):
    """End-to-end test using LIVE Gemini embeddings (gemini-embedding-001) stored in DB."""
    SessionLocal, _ = make_test_db_and_store(tmp_path, "live_gemini.db")
    with SessionLocal() as s:
        s.add(db_mod.User(id="u1", email="u1@example.com", password_hash="$2b$12$x", full_name="U1"))
        s.add(db_mod.Document(id="cd", user_id="u1", file_name="CloudDesk.pdf", file_type="pdf", file_size_bytes=500, status="ready"))
        s.add(db_mod.Document(id="tr", user_id="u1", file_name="Travel.pdf", file_type="pdf", file_size_bytes=500, status="ready"))
        s.commit()

    # Uses real GeminiEmbeddingService (no mock!)
    store = PgVectorStore(session_factory=SessionLocal)
    store.add_chunks(
        [
            {
                "chroma_id": "cd_0",
                "document_id": "cd",
                "file_name": "CloudDesk.pdf",
                "file_type": "pdf",
                "chunk_index": 0,
                "page_number": 1,
                "section_title": "",
                "location": "Page 1",
                "text": "CloudDesk solves the problem of disorganized documents by enabling cited AI Q&A over PDF and DOCX files.",
            },
            {
                "chroma_id": "tr_0",
                "document_id": "tr",
                "file_name": "Travel.pdf",
                "file_type": "pdf",
                "chunk_index": 0,
                "page_number": 1,
                "section_title": "",
                "location": "Page 1",
                "text": "Hotel meal reimbursements require original itemized receipts.",
            },
        ],
        user_id="u1",
    )

    matches = store.search_chunks(query="What problem does CloudDesk solve?", top_k=2, user_id="u1")
    assert matches[0]["file_name"] == "CloudDesk.pdf"
    assert matches[0]["distance"] < 0.45
    assert matches[1]["distance"] > matches[0]["distance"]
