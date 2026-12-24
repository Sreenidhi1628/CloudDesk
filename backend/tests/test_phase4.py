"""Phase 4 tests: grounded RAG Q&A, citation verification, and not-found refusal."""

import io
from pathlib import Path
import sys

from fastapi.testclient import TestClient
import pytest
from reportlab.pdfgen import canvas

BACKEND_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND_DIR))

import main
from services.rag_service import NOT_FOUND_MESSAGE, answer_question, build_citations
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
    uploads = tmp_path / "uploads"
    uploads.mkdir()
    metadata = tmp_path / "documents.json"
    metadata.write_text("[]", encoding="utf-8")
    store = VectorStore(persist_dir=tmp_path / "chroma_data", collection_name="test_rag")

    monkeypatch.setattr(main, "UPLOAD_DIR", uploads)
    monkeypatch.setattr(main, "METADATA_FILE", metadata)
    monkeypatch.setattr(main, "vector_store", store)

    client = TestClient(main.app)
    pdf_bytes = make_pdf_bytes([
        "CloudDesk Overview: CloudDesk helps students manage PDF and DOCX files with AI search.",
        "Submission Schedule: The final thesis deadline is 15 March 2027 and viva is 2 April 2027.",
    ])
    resp = client.post(
        "/api/v1/documents/upload",
        files={"file": ("thesis_guide.pdf", pdf_bytes, "application/pdf")},
    )
    assert resp.status_code == 201
    return client, resp.json(), store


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
    client, _, _ = rag_env
    resp = client.post(
        "/api/v1/chat",
        json={"question": "What is the recipe for chocolate lava cake?"},
    )
    assert resp.status_code == 200, resp.text
    data = resp.json()
    assert data["is_grounded"] is False
    assert data["content"] == NOT_FOUND_MESSAGE
    assert data["citations"] == []


def test_chat_answers_from_pdf_with_live_gemini_and_citations(rag_env):
    client, doc, _ = rag_env
    resp = client.post(
        "/api/v1/chat",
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
