"""Authentication helpers: bcrypt password hashing and JWT token handling."""

from datetime import datetime, timedelta, timezone
import os
from pathlib import Path
from typing import Optional

import bcrypt
from dotenv import load_dotenv
import jwt

ENV_PATH = Path(__file__).resolve().parent.parent / ".env"
load_dotenv(ENV_PATH)

JWT_ALGORITHM = "HS256"
ACCESS_TOKEN_EXPIRE_HOURS = 24
GOOGLE_VALID_ISSUERS = {"accounts.google.com", "https://accounts.google.com"}


def get_google_client_id() -> str:
    return os.getenv("GOOGLE_CLIENT_ID", "").strip()


def verify_google_id_token(token: str) -> dict:
    """Verify a Google Identity Services ID token (signature, audience, issuer, expiry, email_verified).

    Returns normalized dict: {sub, email, full_name}.
    Raises RuntimeError if GOOGLE_CLIENT_ID is not configured, or ValueError if invalid.
    """
    client_id = get_google_client_id()
    if not client_id or client_id == "PASTE_CLIENT_ID":
        raise RuntimeError(
            "Google Sign-In is not configured on the server yet (GOOGLE_CLIENT_ID missing)."
        )

    from google.auth.transport import requests as google_requests
    from google.oauth2 import id_token as google_id_token

    request = google_requests.Request()
    # Verifies cryptographic signature against Google's certs, aud, and exp
    payload = google_id_token.verify_oauth2_token(token, request, audience=client_id)

    issuer = str(payload.get("iss") or "")
    if issuer not in GOOGLE_VALID_ISSUERS:
        raise ValueError("Invalid Google token issuer.")

    if not payload.get("email_verified"):
        raise ValueError("Your Google email address must be verified to sign in.")

    email = str(payload.get("email") or "").strip().lower()
    sub = str(payload.get("sub") or "").strip()
    if not email or not sub:
        raise ValueError("Google token is missing required account information.")

    full_name = str(payload.get("name") or email.split("@")[0]).strip()[:120]
    return {"sub": sub, "email": email, "full_name": full_name}


def _get_secret() -> str:
    secret = os.getenv("JWT_SECRET_KEY", "")
    if not secret or secret == "change_this_to_a_long_random_string":
        raise RuntimeError(
            "JWT_SECRET_KEY is not configured. Add a strong random secret to backend/.env."
        )
    return secret


def hash_password(password: str) -> str:
    """Hash a plaintext password using bcrypt."""
    salt = bcrypt.gensalt()
    return bcrypt.hashpw(password.encode("utf-8"), salt).decode("utf-8")


def verify_password(plain_password: str, password_hash: str) -> bool:
    """Verify a plaintext password against its stored bcrypt hash."""
    try:
        return bcrypt.checkpw(
            plain_password.encode("utf-8"),
            password_hash.encode("utf-8"),
        )
    except ValueError:
        return False


def create_access_token(user_id: str, email: str, role: str = "user") -> str:
    """Create a signed JWT access token."""
    expire = datetime.now(timezone.utc) + timedelta(hours=ACCESS_TOKEN_EXPIRE_HOURS)
    payload = {
        "sub": user_id,
        "email": email,
        "role": role,
        "exp": expire,
    }
    return jwt.encode(payload, _get_secret(), algorithm=JWT_ALGORITHM)


def decode_access_token(token: str) -> Optional[dict]:
    """Decode and validate a JWT access token. Returns None if invalid or expired."""
    try:
        return jwt.decode(token, _get_secret(), algorithms=[JWT_ALGORITHM])
    except jwt.PyJWTError:
        return None
