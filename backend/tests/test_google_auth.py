"""Tests for Google Identity Services auth, token checks, and safe account linking."""

from pathlib import Path
import sys

from fastapi.testclient import TestClient
import pytest

BACKEND_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND_DIR))

from conftest import make_test_db_and_store
import main
from services import auth_service, db as db_mod


@pytest.fixture
def google_app(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("JWT_SECRET_KEY", "test_secret_key_for_google_auth_1234567890")
    monkeypatch.setenv("GOOGLE_CLIENT_ID", "test-client-id.apps.googleusercontent.com")
    TestingSession, store = make_test_db_and_store(tmp_path, "google_auth.db")

    def override_get_db():
        session = TestingSession()
        try:
            yield session
        finally:
            session.close()

    monkeypatch.setattr(main, "vector_store", store)
    main.app.dependency_overrides[db_mod.get_db] = override_get_db
    client = TestClient(main.app)
    yield client, TestingSession
    main.app.dependency_overrides.clear()


def test_new_google_user_gets_passwordless_account_and_jwt(google_app, monkeypatch):
    client, SessionLocal = google_app
    monkeypatch.setattr(
        main,
        "verify_google_id_token",
        lambda _tok: {"sub": "g-sub-1", "email": "maya@example.com", "full_name": "Maya Rao"},
    )

    resp = client.post("/api/v1/auth/google", json={"id_token": "fake.valid.google.token"})
    assert resp.status_code == 200, resp.text
    data = resp.json()
    assert data["user"]["email"] == "maya@example.com"
    assert data["access_token"]

    with SessionLocal() as s:
        u = s.query(db_mod.User).filter_by(email="maya@example.com").first()
        assert u is not None
        assert u.password_hash is None
        assert u.google_sub == "g-sub-1"

    # Password login on Google-only account returns a clear 401 message
    pw_resp = client.post("/api/v1/auth/login", json={"email": "maya@example.com", "password": "any"})
    assert pw_resp.status_code == 401
    assert "Google" in pw_resp.json()["detail"]

    # Returning Google user signs right back in
    resp2 = client.post("/api/v1/auth/google", json={"id_token": "fake.valid.google.token"})
    assert resp2.status_code == 200
    assert resp2.json()["user"]["id"] == data["user"]["id"]


def test_existing_password_account_requires_password_once_to_link(google_app, monkeypatch):
    client, SessionLocal = google_app

    # Create password account first
    reg = client.post(
        "/api/v1/auth/register",
        json={"full_name": "Arjun", "email": "arjun@example.com", "password": "OriginalPassword1!"},
    )
    assert reg.status_code == 201

    monkeypatch.setattr(
        main,
        "verify_google_id_token",
        lambda _tok: {"sub": "g-sub-2", "email": "arjun@example.com", "full_name": "Arjun"},
    )

    # First Google sign-in without password asks to link (409)
    res_prompt = client.post("/api/v1/auth/google", json={"id_token": "fake.valid.google.token"})
    assert res_prompt.status_code == 409
    assert res_prompt.json()["needs_password_link"] is True

    # Wrong password is rejected (401)
    res_wrong = client.post(
        "/api/v1/auth/google",
        json={"id_token": "fake.valid.google.token", "password": "WrongPassword!"},
    )
    assert res_wrong.status_code == 401

    # Correct password links Google and returns JWT
    res_link = client.post(
        "/api/v1/auth/google",
        json={"id_token": "fake.valid.google.token", "password": "OriginalPassword1!"},
    )
    assert res_link.status_code == 200, res_link.text
    assert res_link.json()["access_token"]

    with SessionLocal() as s:
        u = s.query(db_mod.User).filter_by(email="arjun@example.com").first()
        assert u.google_sub == "g-sub-2"
        assert u.password_hash is not None

    # Next Google sign-in works immediately without asking for password again
    res_next = client.post("/api/v1/auth/google", json={"id_token": "fake.valid.google.token"})
    assert res_next.status_code == 200


def test_verify_google_id_token_checks_issuer_and_verified_email(monkeypatch):
    monkeypatch.setenv("GOOGLE_CLIENT_ID", "my-client.apps.googleusercontent.com")
    from google.oauth2 import id_token as google_id_token

    # Reject wrong issuer
    monkeypatch.setattr(
        google_id_token,
        "verify_oauth2_token",
        lambda *_args, **_kwargs: {
            "iss": "https://evil.example.com",
            "email": "a@example.com",
            "email_verified": True,
            "sub": "123",
        },
    )
    with pytest.raises(ValueError, match="issuer"):
        auth_service.verify_google_id_token("token")

    # Reject unverified email
    monkeypatch.setattr(
        google_id_token,
        "verify_oauth2_token",
        lambda *_args, **_kwargs: {
            "iss": "https://accounts.google.com",
            "email": "a@example.com",
            "email_verified": False,
            "sub": "123",
        },
    )
    with pytest.raises(ValueError, match="verified"):
        auth_service.verify_google_id_token("token")
