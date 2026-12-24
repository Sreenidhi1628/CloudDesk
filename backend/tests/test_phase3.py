"""Phase 3 tests: PDF/DOCX extraction, chunking, and ChromaDB indexing (with Auth + DB)."""

import io
from pathlib import Path
import sys

from docx import Document as DocxDocument
from fastapi.testclient import TestClient
import pytest
from reportlab.pdfgen import canvas
from sqlalchemy.orm import sessionmaker

BACKEND_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND_DIR))

import main
from services import cloudinary_service, db as db_mod
from services.chunker_service import chunk_units, split_text_with_overlap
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
    """Run FastAPI with isolated SQLite DB, ChromaDB, and mocked Cloudinary."""
    monkeypatch.setenv("JWT_SECRET_KEY", "test_secret_key_for_phase3_that_is_long_enough_1234")
    engine = db_mod.build_engine(f"sqlite:///{tmp_path / 'test_p3.db'}")
    TestingSession = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    db_mod.Base.metadata.create_all(bind=engine)

    def override_get_db():
        session = TestingSession()
        try:
            yield session
        finally:
            session.close()

    store = VectorStore(persist_dir=tmp_path / "chroma_data", collection_name="test_p3_chunks")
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
        json={"full_name": "Tester", "email": "p3@example.com", "password": "password123"},
    )
    token = client.post(
        "/api/v1/auth/login",
        json={"email": "p3@example.com", "password": "password123"},
    ).json()["access_token"]
    headers = {"Authorization": f"Bearer {token}"}
    user_id = client.get("/api/v1/auth/me", headers=headers).json()["id"]

    yield client, headers, user_id, store
    main.app.dependency_overrides.clear()


def test_split_text_with_overlap():
    long_text = " ".join(f"word{i}" for i in range(250))
    chunks = split_text_with_overlap(long_text, chunk_size=200, overlap=40)
    assert len(chunks) > 1
    assert all(len(c) <= 200 for c in chunks)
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
    client, headers, user_id, store = isolated_env

    pdf_bytes = make_pdf_bytes([
        "Project Overview: CloudDesk is a document management platform.",
        "Submission Deadline: The final report is due on 15 March 2027.",
    ])
    resp = client.post(
        "/api/v1/documents/upload",
        headers=headers,
        files={"file": ("proposal.pdf", pdf_bytes, "application/pdf")},
    )
    assert resp.status_code == 201, resp.text
    doc = resp.json()
    assert doc["status"] == "ready"
    assert doc["page_count"] == 2
    assert doc["chunk_count"] == 2
    assert store.count() == 2

    chunks_resp = client.get(f"/api/v1/documents/{doc['id']}/chunks", headers=headers)
    assert chunks_resp.status_code == 200
    chunks = chunks_resp.json()
    assert chunks[0]["file_name"] == "proposal.pdf"
    assert chunks[0]["location"] == "Page 1"
    assert chunks[1]["location"] == "Page 2"

    matches = store.search_chunks("When is the final report deadline?", top_k=1, user_id=user_id)
    assert len(matches) == 1
    assert matches[0]["location"] == "Page 2"
    assert "15 March 2027" in matches[0]["text"]

    del_resp = client.delete(f"/api/v1/documents/{doc['id']}", headers=headers)
    assert del_resp.status_code == 204
    assert store.count() == 0
    assert client.get(f"/api/v1/documents/{doc['id']}", headers=headers).status_code == 404


def test_docx_upload_indexes_sections(isolated_env):
    client, headers, user_id, store = isolated_env

    docx_bytes = make_docx_bytes([
        ("Overview", "This agreement defines cloud hosting services."),
        ("Termination", "Either party may terminate with 30 days written notice."),
    ])
    resp = client.post(
        "/api/v1/documents/upload",
        headers=headers,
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

    chunks = client.get(f"/api/v1/documents/{doc['id']}/chunks", headers=headers).json()
    assert chunks[0]["location"] == "Section: Overview"
    assert chunks[1]["location"] == "Section: Termination"

    matches = store.search_chunks("How many days notice to terminate?", top_k=1, user_id=user_id)
    assert len(matches) == 1
    assert matches[0]["section_title"] == "Termination"
    assert "30 days" in matches[0]["text"]


def test_corrupt_pdf_marks_failed_gracefully(isolated_env):
    client, headers, _, store = isolated_env

    resp = client.post(
        "/api/v1/documents/upload",
        headers=headers,
        files={"file": ("broken.pdf", b"not a real pdf file", "application/pdf")},
    )
    assert resp.status_code == 201
    doc = resp.json()
    assert doc["status"] == "failed"
    assert doc["error_message"] is not None
    assert doc["chunk_count"] == 0
    assert store.count() == 0
