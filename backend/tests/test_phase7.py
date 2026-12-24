"""Phase 7 tests: Auth (bcrypt + JWT), DB isolation, and ChromaDB per-user filtering."""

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
from services.vector_service import VectorStore


def make_pdf_bytes(text: str) -> bytes:
    buf = io.BytesIO()
    pdf = canvas.Canvas(buf)
    t = pdf.beginText(72, 750)
    t.textLine(text)
    pdf.drawText(t)
    pdf.showPage()
    pdf.save()
    return buf.getvalue()


@pytest.fixture
def isolated_app(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Run FastAPI against a temp SQLite DB, temp ChromaDB, and mocked Cloudinary."""
    monkeypatch.setenv("JWT_SECRET_KEY", "test_secret_key_that_is_long_enough_for_hs256_123456")

    engine = db_mod.build_engine(f"sqlite:///{tmp_path / 'test.db'}")
    TestingSession = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    db_mod.Base.metadata.create_all(bind=engine)

    def override_get_db():
        session = TestingSession()
        try:
            yield session
        finally:
            session.close()

    store = VectorStore(persist_dir=tmp_path / "chroma", collection_name="test_phase7")
    deleted_public_ids: list[str] = []

    monkeypatch.setattr(main, "vector_store", store)
    monkeypatch.setattr(
        cloudinary_service,
        "upload_raw_file",
        lambda path, pid: (f"clouddesk/{pid}", f"https://res.cloudinary.com/demo/raw/upload/{pid}"),
    )
    monkeypatch.setattr(
        cloudinary_service,
        "delete_raw_file",
        lambda pid: deleted_public_ids.append(pid),
    )

    main.app.dependency_overrides[db_mod.get_db] = override_get_db
    client = TestClient(main.app)
    yield client, TestingSession, store, deleted_public_ids
    main.app.dependency_overrides.clear()


def _register_and_login(client: TestClient, full_name: str, email: str, password: str) -> str:
    reg = client.post(
        "/api/v1/auth/register",
        json={"full_name": full_name, "email": email, "password": password},
    )
    assert reg.status_code == 201, reg.text
    login = client.post("/api/v1/auth/login", json={"email": email, "password": password})
    assert login.status_code == 200, login.text
    return login.json()["access_token"]


def test_auth_register_hash_login_and_me(isolated_app):
    client, SessionLocal, _, _ = isolated_app

    token = _register_and_login(client, "Alice Student", "alice@example.com", "secret123")

    # Duplicate email rejected
    dup = client.post(
        "/api/v1/auth/register",
        json={"full_name": "Alice 2", "email": "alice@example.com", "password": "secret123"},
    )
    assert dup.status_code == 400

    # Password is stored hashed, never plaintext
    with SessionLocal() as session:
        user = session.query(db_mod.User).filter_by(email="alice@example.com").first()
        assert user is not None
        assert user.password_hash != "secret123"
        assert user.password_hash.startswith("$2")

    # Wrong password rejected
    bad_login = client.post("/api/v1/auth/login", json={"email": "alice@example.com", "password": "wrong"})
    assert bad_login.status_code == 401

    # /me requires valid token
    assert client.get("/api/v1/auth/me").status_code == 401
    me = client.get("/api/v1/auth/me", headers={"Authorization": f"Bearer {token}"})
    assert me.status_code == 200
    assert me.json()["email"] == "alice@example.com"


def test_strict_per_user_isolation(isolated_app):
    client, _, store, deleted_pids = isolated_app

    token_a = _register_and_login(client, "Alice", "alice@example.com", "passwordA")
    token_b = _register_and_login(client, "Bob", "bob@example.com", "passwordB")
    hdr_a = {"Authorization": f"Bearer {token_a}"}
    hdr_b = {"Authorization": f"Bearer {token_b}"}

    # Alice creates a folder and uploads a secret PDF
    folder = client.post("/api/v1/folders", json={"name": "Private"}, headers=hdr_a).json()
    up = client.post(
        f"/api/v1/documents/upload?folder_id={folder['id']}",
        headers=hdr_a,
        files={"file": ("alice_secret.pdf", make_pdf_bytes("Alice secret code is ALPHA-99."), "application/pdf")},
    )
    assert up.status_code == 201, up.text
    doc_a = up.json()
    assert doc_a["status"] == "ready"
    assert doc_a["cloudinary_url"].startswith("https://res.cloudinary.com/")

    # Bob sees zero folders and zero documents
    assert client.get("/api/v1/folders", headers=hdr_b).json() == []
    assert client.get("/api/v1/documents", headers=hdr_b).json() == []

    # Bob cannot read, download, inspect chunks, or delete Alice's document
    assert client.get(f"/api/v1/documents/{doc_a['id']}", headers=hdr_b).status_code == 404
    assert client.get(f"/api/v1/documents/{doc_a['id']}/download", headers=hdr_b).status_code == 404
    assert client.get(f"/api/v1/documents/{doc_a['id']}/chunks", headers=hdr_b).status_code == 404
    assert client.delete(f"/api/v1/documents/{doc_a['id']}", headers=hdr_b).status_code == 404

    # Bob's ChromaDB search never returns Alice's chunks
    user_b_id = client.get("/api/v1/auth/me", headers=hdr_b).json()["id"]
    assert store.search_chunks("Alice secret code ALPHA-99", user_id=user_b_id) == []

    # Alice can delete her own doc -> cleans ChromaDB + calls Cloudinary delete
    assert client.delete(f"/api/v1/documents/{doc_a['id']}", headers=hdr_a).status_code == 204
    assert store.count() == 0
    assert len(deleted_pids) == 1
