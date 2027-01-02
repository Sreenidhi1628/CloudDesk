"""Tests for Forgot password / Reset password flow, hashing, expiry, single-use, and rate limiting."""

from datetime import datetime, timedelta, timezone
from pathlib import Path
import sys
from urllib.parse import parse_qs, urlparse

from fastapi.testclient import TestClient
import pytest

BACKEND_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND_DIR))

from conftest import make_test_db_and_store
import main
from services import db as db_mod


@pytest.fixture
def reset_app(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("JWT_SECRET_KEY", "test_secret_key_for_reset_flow_1234567890")
    main._reset_rate_buckets.clear()
    TestingSession, store = make_test_db_and_store(tmp_path, "reset_auth.db")

    def override_get_db():
        session = TestingSession()
        try:
            yield session
        finally:
            session.close()

    sent_emails: list[dict] = []

    def fake_send_email(to_email: str, full_name: str, reset_link: str):
        sent_emails.append({"to": to_email, "name": full_name, "link": reset_link})

    monkeypatch.setattr(main, "vector_store", store)
    monkeypatch.setattr(main, "send_password_reset_email", fake_send_email)
    main.app.dependency_overrides[db_mod.get_db] = override_get_db
    client = TestClient(main.app)
    yield client, TestingSession, sent_emails
    main.app.dependency_overrides.clear()
    main._reset_rate_buckets.clear()


def _extract_token(link: str) -> str:
    return parse_qs(urlparse(link).query)["reset_token"][0]


def test_same_message_for_registered_and_unregistered_email(reset_app):
    client, _, sent = reset_app
    client.post(
        "/api/v1/auth/register",
        json={"full_name": "Neha", "email": "neha@example.com", "password": "OldPassword1!"},
    )

    r_real = client.post("/api/v1/auth/forgot-password", json={"email": "neha@example.com"})
    r_fake = client.post("/api/v1/auth/forgot-password", json={"email": "nobody@example.com"})
    assert r_real.status_code == 200
    assert r_fake.status_code == 200
    assert r_real.json() == r_fake.json()
    assert len(sent) == 1
    assert sent[0]["to"] == "neha@example.com"


def test_reset_token_is_hashed_single_use_and_updates_password(reset_app):
    client, SessionLocal, sent = reset_app
    client.post(
        "/api/v1/auth/register",
        json={"full_name": "Rohan", "email": "rohan@example.com", "password": "OldPassword1!"},
    )

    r_req = client.post("/api/v1/auth/forgot-password", json={"email": "rohan@example.com"})
    assert r_req.status_code == 200
    raw_token = _extract_token(sent[0]["link"])

    # Token is stored hashed, never plaintext
    with SessionLocal() as s:
        row = s.query(db_mod.PasswordResetToken).first()
        assert row is not None
        assert row.token_hash != raw_token
        assert len(row.token_hash) == 64  # SHA-256 hex

    # Reset succeeds once
    r_reset = client.post(
        "/api/v1/auth/reset-password",
        json={"token": raw_token, "new_password": "NewPassword2!"},
    )
    assert r_reset.status_code == 200

    # Old password fails, new password works
    assert client.post("/api/v1/auth/login", json={"email": "rohan@example.com", "password": "OldPassword1!"}).status_code == 401
    assert client.post("/api/v1/auth/login", json={"email": "rohan@example.com", "password": "NewPassword2!"}).status_code == 200

    # Reusing the same token fails
    r_reuse = client.post(
        "/api/v1/auth/reset-password",
        json={"token": raw_token, "new_password": "ThirdPassword3!"},
    )
    assert r_reuse.status_code == 400


def test_expired_reset_token_is_rejected(reset_app):
    client, SessionLocal, sent = reset_app
    client.post(
        "/api/v1/auth/register",
        json={"full_name": "Priya", "email": "priya@example.com", "password": "OldPassword1!"},
    )
    client.post("/api/v1/auth/forgot-password", json={"email": "priya@example.com"})
    raw_token = _extract_token(sent[0]["link"])

    with SessionLocal() as s:
        row = s.query(db_mod.PasswordResetToken).first()
        row.expires_at = datetime.now(timezone.utc) - timedelta(minutes=1)
        s.commit()

    r_expired = client.post(
        "/api/v1/auth/reset-password",
        json={"token": raw_token, "new_password": "NewPassword2!"},
    )
    assert r_expired.status_code == 400
    assert "expired" in r_expired.json()["detail"].lower()


def test_forgot_password_rate_limit_returns_429(reset_app):
    client, _, _ = reset_app
    for _ in range(3):
        assert client.post("/api/v1/auth/forgot-password", json={"email": "spam@example.com"}).status_code == 200
    blocked = client.post("/api/v1/auth/forgot-password", json={"email": "spam@example.com"})
    assert blocked.status_code == 429
