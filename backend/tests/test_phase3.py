"""Phase 3 tests: PDF/DOCX extraction, chunking, and ChromaDB indexing."""

import io
from pathlib import Path
import sys

from docx import Document as DocxDocument
from fastapi.testclient import TestClient
import pytest
from reportlab.pdfgen import canvas

BACKEND_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND_DIR))

import main
from services.chunker_service import chunk_units, split_text_with_overlap
from services.parser_service import extract_document
from services.vector_service import VectorStore


def make_pdf_bytes(pages: list[str]) -> bytes:
    """Create a real multi-page PDF in memory using ReportLab."""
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


def make_docx_bytes(sections: list[tuple[str, str]]) -> bytes:
    """Create a real DOCX with Heading 1 sections in memory."""
    doc = DocxDocument()
    for heading, body in sections:
        doc.add_heading(heading, level=1)
        doc.add_paragraph(body)
    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


@pytest.fixture
def isolated_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Redirect uploads, metadata JSON, and ChromaDB to a temp folder per test."""
    uploads = tmp_path / "uploads"
    uploads.mkdir()
    metadata = tmp_path / "documents.json"
    metadata.write_text("[]", encoding="utf-8")
    store = VectorStore(persist_dir=tmp_path / "chroma_data", collection_name="test_chunks")

    monkeypatch.setattr(main, "UPLOAD_DIR", uploads)
    monkeypatch.setattr(main, "METADATA_FILE", metadata)
    monkeypatch.setattr(main, "vector_store", store)

    client = TestClient(main.app)
    return client, uploads, store


def test_split_text_with_overlap():
    long_text = " ".join(f"word{i}" for i in range(250))
    chunks = split_text_with_overlap(long_text, chunk_size=200, overlap=40)
    assert len(chunks) > 1
    assert all(len(c) <= 200 for c in chunks)
    # Consecutive chunks should share overlapping words
    assert any(w in chunks[1] for w in chunks[0].split()[-5:])


def test_chunk_units_preserves_metadata():
    units = [
        {"text": "Alpha beta gamma.", "page_number": 2, "section_title": "", "location": "Page 2"},
        {"text": "Payment is due in 30 days.", "page_number": None, "section_title": "Payment Terms", "location": "Section: Payment Terms"},
    ]
    chunks = chunk_units(units, document_id="doc-1", file_name="demo.pdf", file_type="pdf")
    assert len(chunks) == 2
    assert chunks[0]["chroma_id"] == "doc-1_0"
    assert chunks[0]["page_number"] == 2
    assert chunks[0]["location"] == "Page 2"
    assert chunks[1]["section_title"] == "Payment Terms"
    assert chunks[1]["location"] == "Section: Payment Terms"


def test_pdf_upload_indexes_pages_and_cleans_up_on_delete(isolated_env):
    client, uploads, store = isolated_env

    pdf_bytes = make_pdf_bytes([
        "Project Overview: CloudDesk is a document management platform.",
        "Submission Deadline: The final report is due on 15 March 2027.",
    ])
    resp = client.post(
        "/api/v1/documents/upload",
        files={"file": ("proposal.pdf", pdf_bytes, "application/pdf")},
    )
    assert resp.status_code == 201, resp.text
    doc = resp.json()
    assert doc["status"] == "ready"
    assert doc["page_count"] == 2
    assert doc["chunk_count"] == 2
    assert store.count() == 2

    # Inspect chunks endpoint
    chunks_resp = client.get(f"/api/v1/documents/{doc['id']}/chunks")
    assert chunks_resp.status_code == 200
    chunks = chunks_resp.json()
    assert chunks[0]["file_name"] == "proposal.pdf"
    assert chunks[0]["location"] == "Page 1"
    assert chunks[1]["location"] == "Page 2"

    # Semantic search should find Page 2 for deadline question
    matches = store.search_chunks("When is the final report deadline?", top_k=1)
    assert len(matches) == 1
    assert matches[0]["location"] == "Page 2"
    assert "15 March 2027" in matches[0]["text"]

    # Delete removes file, metadata, and ChromaDB vectors
    del_resp = client.delete(f"/api/v1/documents/{doc['id']}")
    assert del_resp.status_code == 204
    assert store.count() == 0
    assert not (uploads / doc["stored_name"]).exists()
    assert client.get(f"/api/v1/documents/{doc['id']}").status_code == 404


def test_docx_upload_indexes_sections(isolated_env):
    client, _, store = isolated_env

    docx_bytes = make_docx_bytes([
        ("Overview", "This agreement defines cloud hosting services."),
        ("Termination", "Either party may terminate with 30 days written notice."),
    ])
    resp = client.post(
        "/api/v1/documents/upload",
        files={
            "file": (
                "agreement.docx",
                docx_bytes,
                "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            )
        },
    )
    assert resp.status_code == 201, resp.text
    doc = resp.json()
    assert doc["status"] == "ready"
    assert doc["section_count"] == 2
    assert doc["chunk_count"] == 2

    chunks = client.get(f"/api/v1/documents/{doc['id']}/chunks").json()
    assert chunks[0]["location"] == "Section: Overview"
    assert chunks[1]["location"] == "Section: Termination"

    matches = store.search_chunks("How many days notice to terminate?", top_k=1)
    assert len(matches) == 1
    assert matches[0]["section_title"] == "Termination"
    assert "30 days" in matches[0]["text"]


def test_corrupt_pdf_marks_failed_gracefully(isolated_env):
    client, _, store = isolated_env

    resp = client.post(
        "/api/v1/documents/upload",
        files={"file": ("broken.pdf", b"not a real pdf file", "application/pdf")},
    )
    assert resp.status_code == 201
    doc = resp.json()
    assert doc["status"] == "failed"
    assert doc["error_message"] is not None
    assert doc["chunk_count"] == 0
    assert store.count() == 0
