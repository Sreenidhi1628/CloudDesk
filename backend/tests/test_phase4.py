"""Phase 4 tests: grounded RAG Q&A, citation verification, and not-found refusal."""

import io
from pathlib import Path
import sys

from fastapi.testclient import TestClient
import pytest
from reportlab.pdfgen import canvas
from sqlalchemy.orm import sessionmaker

BACKEND_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND_DIR))

import main
from services import cloudinary_service, db as db_mod
from services.rag_service import NOT_FOUND_MESSAGE, build_citations
from services.vector_service import VectorStore


def make_pdf_bytes(pages: list[str]) -> bytes:
    buf = io.BytesIO()
    pdf = canvas.Canvas(buf)
    for page_text in pages:
        text_obj = pdf.beginText(72, 750)
        for line in page_text.split("\n"):
            text_obj.textLine(line)
        pdf.drawText(text_obj)
        pdf.showPage()
    pdf.save()
    return buf.getvalue()


@pytest.fixture
def rag_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("JWT_SECRET_KEY", "test_secret_key_for_phase4_that_is_long_enough_1234")
    engine = db_mod.build_engine(f"sqlite:///{tmp_path / 'test_p4.db'}")
    TestingSession = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    db_mod.Base.metadata.create_all(bind=engine)

    def override_get_db():
        session = TestingSession()
        try:
            yield session
        finally:
            session.close()

    store = VectorStore(persist_dir=tmp_path / "chroma_data", collection_name="test_rag")
    monkeypatch.setattr(main, "vector_store", store)
    monkeypatch.setattr(
        cloudinary_service,
        "upload_raw_file",
        lambda path, pid: (f"clouddesk/{pid}", f"https://res.cloudinary.com/demo/raw/upload/{pid}"),
    )
    monkeypatch.setattr(cloudinary_service, "delete_raw_file", lambda pid: None)
    main.app.dependency_overrides[db_mod.get_db] = override_get_db

    client = TestClient(main.app)
    client.post(
        "/api/v1/auth/register",
        json={"full_name": "RAG Tester", "email": "p4@example.com", "password": "password123"},
    )
    token = client.post(
        "/api/v1/auth/login",
        json={"email": "p4@example.com", "password": "password123"},
    ).json()["access_token"]
    headers = {"Authorization": f"Bearer {token}"}

    pdf_bytes = make_pdf_bytes([
        "CloudDesk Overview: CloudDesk helps students manage PDF and DOCX files with AI search.",
        "Submission Schedule: The final thesis deadline is 15 March 2027 and viva is 2 April 2027.",
    ])
    resp = client.post(
        "/api/v1/documents/upload",
        headers=headers,
        files={"file": ("thesis_guide.pdf", pdf_bytes, "application/pdf")},
    )
    assert resp.status_code == 201
    yield client, headers, resp.json(), store
    main.app.dependency_overrides.clear()


def test_build_citations_filters_invented_ids():
    tag_map = {
        "C1": {
            "document_id": "doc-1",
            "file_name": "a.pdf",
            "location": "Page 1",
            "text": "Sample text from page 1.",
        }
    }
    citations = build_citations(["C1", "C99", "FAKE"], tag_map)
    assert len(citations) == 1
    assert citations[0]["file_name"] == "a.pdf"
    assert citations[0]["location"] == "Page 1"


def test_chat_returns_not_found_when_no_relevant_chunks(rag_env):
    client, headers, _, _ = rag_env
    resp = client.post(
        "/api/v1/chat",
        headers=headers,
        json={"question": "What is the recipe for chocolate lava cake?"},
    )
    assert resp.status_code == 200, resp.text
    data = resp.json()
    assert data["is_grounded"] is False
    assert data["content"] == NOT_FOUND_MESSAGE
    assert data["citations"] == []


def test_chat_answers_from_pdf_with_live_gemini_and_citations(rag_env):
    client, headers, doc, _ = rag_env
    resp = client.post(
        "/api/v1/chat",
        headers=headers,
        json={
            "question": "When is the final thesis submission deadline?",
            "document_ids": [doc["id"]],
        },
    )
    assert resp.status_code == 200, resp.text
    data = resp.json()
    assert data["is_grounded"] is True
    assert "15 March 2027" in data["content"]
    assert len(data["citations"]) >= 1
    assert data["citations"][0]["file_name"] == "thesis_guide.pdf"
    assert data["citations"][0]["location"] == "Page 2"
