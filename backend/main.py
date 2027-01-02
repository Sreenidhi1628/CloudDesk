"""CloudDesk Backend — Phase 7: Auth, PostgreSQL, Cloudinary & Agentic RAG.

All user data (accounts, folders, document metadata, chunk previews, chat
history, and cached insights) lives in PostgreSQL. Original PDF and DOCX files
live in Cloudinary. Vectors live in ChromaDB with strict per-user filtering so
every user sees only their own documents and answers.
"""

from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
import hashlib
import logging
from pathlib import Path
import secrets
import time
from typing import Optional
from uuid import uuid4

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

from fastapi import Depends, FastAPI, File, HTTPException, Query, Request, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy.orm import Session

from services import cloudinary_service
from services.agent_service import (
    MAX_SEARCH_RETRIES,
    compare_documents,
    extract_key_info,
    run_agent,
    summarize_document,
)
from services.auth_service import (
    create_access_token,
    decode_access_token,
    hash_password,
    verify_google_id_token,
    verify_password,
)
from services.chunker_service import chunk_units
from services.db import (
    ChatMessage,
    ChatSession,
    Document,
    DocumentChunk,
    DocumentInsight,
    Folder,
    PasswordResetToken,
    User,
    check_db_connection,
    get_db,
    init_db,
)
from services.email_service import get_frontend_url, send_password_reset_email
from services.llm_service import (
    FRIENDLY_BUSY_MESSAGE,
    LLMServiceUnavailableError,
    LLMTimeoutError,
)
from services.parser_service import extract_document
from services.rag_service import answer_question
from services.vector_service import vector_store

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
TMP_UPLOAD_DIR = BASE_DIR / "uploads"
TMP_UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

ALLOWED_EXTENSIONS = {".pdf", ".docx"}
MAX_FILE_SIZE_MB = 10
MAX_FILE_SIZE_BYTES = MAX_FILE_SIZE_MB * 1024 * 1024
CHUNK_SIZE_BYTES = 1024 * 1024

bearer_scheme = HTTPBearer(auto_error=False)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Initialize PostgreSQL tables on server startup."""
    init_db()
    yield


OPENAPI_TAGS = [
    {"name": "Health", "description": "Service status and dependency health checks."},
    {"name": "Auth", "description": "Account registration, JWT login, and current user profile."},
    {"name": "Folders", "description": "Create, list, rename, move, and delete private folders."},
    {"name": "Documents", "description": "Upload PDF/DOCX files to Cloudinary, index in ChromaDB, list, inspect, download, and delete."},
    {"name": "Chat", "description": "Direct grounded Q&A across all ready documents with verified citations."},
    {"name": "Agent", "description": "Agentic Plan → Search → Check → Retry loop with automatic multi-document balancing."},
    {"name": "AI Tools", "description": "Summarise, extract structured key information, compare documents, and view saved insights."},
    {"name": "Chat Sessions", "description": "Manage saved chat conversation sessions."},
]

API_DESCRIPTION = """
**CloudDesk** is an agentic RAG-based document management and knowledge discovery API.

- **Strict Grounding:** Answers come only from the logged-in user’s uploaded PDF and DOCX documents with verified page or section citations.
- **Per-User Isolation:** Every PostgreSQL query and ChromaDB vector search is scoped to the authenticated user.
- **Authentication:** Call `POST /api/v1/auth/login` to receive a JWT token, then click **Authorize** and paste it as your Bearer token.

[Open CloudDesk App](https://clouddesk-l948.onrender.com/) · [Health Check](/api/v1/health)
""".strip()

app = FastAPI(
    title="CloudDesk API",
    version="1.0.0",
    description=API_DESCRIPTION,
    openapi_tags=OPENAPI_TAGS,
    swagger_ui_parameters={"docExpansion": "list", "defaultModelsExpandDepth": 1},
    lifespan=lifespan,
)

ALLOWED_ORIGINS = [
    "https://clouddesk-l948.onrender.com",
    "http://localhost:5173",
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Serializers & Auth Dependency
# ---------------------------------------------------------------------------
def _user_dict(user: User) -> dict:
    return {
        "id": user.id,
        "full_name": user.full_name,
        "email": user.email,
        "role": user.role,
        "created_at": user.created_at.isoformat() if user.created_at else None,
    }


def _doc_dict(doc: Document) -> dict:
    return {
        "id": doc.id,
        "file_name": doc.file_name,
        "file_type": doc.file_type,
        "file_size_bytes": doc.file_size_bytes,
        "folder_id": doc.folder_id,
        "cloudinary_url": doc.cloudinary_url,
        "page_count": doc.page_count,
        "section_count": doc.section_count,
        "chunk_count": doc.chunk_count,
        "status": doc.status,
        "error_message": doc.error_message,
        "created_at": doc.created_at.isoformat() if doc.created_at else None,
        "updated_at": doc.updated_at.isoformat() if doc.updated_at else None,
    }


def get_current_user(
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(bearer_scheme),
    db: Session = Depends(get_db),
) -> User:
    if credentials is None or not credentials.credentials:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required. Please log in.",
        )
    payload = decode_access_token(credentials.credentials)
    if not payload or not payload.get("sub"):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired token. Please log in again.",
        )
    user = db.get(User, payload["sub"])
    if user is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="User account not found.",
        )
    return user


# ---------------------------------------------------------------------------
# Request Schemas
# ---------------------------------------------------------------------------
class RegisterRequest(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "full_name": "Aarav Sharma",
                "email": "aarav@example.com",
                "password": "StrongPassword123!",
            }
        }
    )
    full_name: str = Field(..., min_length=1, max_length=120)
    email: str = Field(..., min_length=3, max_length=255)
    password: str = Field(..., min_length=6, max_length=128)


class LoginRequest(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "email": "aarav@example.com",
                "password": "StrongPassword123!",
            }
        }
    )
    email: str
    password: str


class GoogleAuthRequest(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "id_token": "eyJhbGciOiJSUzI1NiIs...",
                "password": None,
            }
        }
    )
    id_token: str = Field(..., min_length=10)
    password: Optional[str] = None


class ForgotPasswordRequest(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={"example": {"email": "aarav@example.com"}}
    )
    email: str = Field(..., min_length=3, max_length=255)


class ResetPasswordRequest(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "token": "random_reset_token_from_email",
                "new_password": "NewStrongPassword123!",
            }
        }
    )
    token: str = Field(..., min_length=10, max_length=256)
    new_password: str = Field(..., min_length=6, max_length=128)


class FolderCreate(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={"example": {"name": "Research Papers", "parent_id": None}}
    )
    name: str = Field(..., min_length=1, max_length=120)
    parent_id: Optional[str] = None


class FolderUpdate(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={"example": {"name": "Semester 6 Papers", "parent_id": None}}
    )
    name: Optional[str] = Field(default=None, min_length=1, max_length=120)
    parent_id: Optional[str] = None


class DocumentUpdate(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={"example": {"file_name": "final_proposal.pdf", "folder_id": None}}
    )
    file_name: Optional[str] = Field(default=None, min_length=1, max_length=255)
    folder_id: Optional[str] = None


class ChatRequest(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "question": "What deadlines are mentioned across my documents?",
                "document_ids": None,
                "top_k": 8,
            }
        }
    )
    question: str = Field(..., min_length=1, max_length=2000)
    document_ids: Optional[list[str]] = None
    top_k: int = Field(default=8, ge=1, le=20)


class AgentChatRequest(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "question": "Compare the refund policies across my documents.",
                "document_ids": None,
                "max_retries": 2,
            }
        }
    )
    question: str = Field(..., min_length=1, max_length=2000)
    document_ids: Optional[list[str]] = None
    max_retries: int = Field(default=MAX_SEARCH_RETRIES, ge=0, le=3)


class SummarizeRequest(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "example": {"document_id": "00000000-0000-0000-0000-000000000000", "style": "brief"}
        }
    )
    document_id: str
    style: str = Field(default="brief", pattern="^(brief|detailed)$")


class ExtractRequest(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "document_id": "00000000-0000-0000-0000-000000000000",
                "focus": "dates, deadlines, amounts, action items",
            }
        }
    )
    document_id: str
    focus: Optional[str] = None


class CompareRequest(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "document_ids": [
                    "00000000-0000-0000-0000-000000000001",
                    "00000000-0000-0000-0000-000000000002",
                ],
                "focus": "payment terms and cancellation notice",
            }
        }
    )
    document_ids: list[str] = Field(..., min_length=2, max_length=5)
    focus: Optional[str] = None


class ChatSessionCreate(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={"example": {"title": "Project Proposal Q&A"}}
    )
    title: str = Field(default="New Chat", min_length=1, max_length=160)


# ---------------------------------------------------------------------------
# Health & Root
# ---------------------------------------------------------------------------
HOME_PAGE_HTML = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>CloudDesk API</title>
  <style>
    *, *::before, *::after { box-sizing: border-box; }
    body {
      margin: 0;
      min-height: 100dvh;
      display: grid;
      place-items: center;
      padding: 24px;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Inter, Roboto, sans-serif;
      background:
        radial-gradient(circle at 12% 18%, rgba(79, 70, 229, 0.14), transparent 42%),
        radial-gradient(circle at 88% 82%, rgba(124, 58, 237, 0.14), transparent 42%),
        #f4f3fb;
      color: #171526;
      -webkit-font-smoothing: antialiased;
    }
    .card {
      width: 100%;
      max-width: 520px;
      background: #ffffff;
      border: 1px solid #e5e3f1;
      border-radius: 18px;
      padding: 36px;
      box-shadow: 0 12px 36px rgba(23, 21, 38, 0.08), 0 2px 8px rgba(79, 70, 229, 0.06);
      text-align: center;
    }
    .mark {
      width: 52px;
      height: 52px;
      margin: 0 auto 16px;
      border-radius: 14px;
      background: linear-gradient(135deg, #4f46e5 0%, #7c3aed 100%);
      color: #fff;
      font-weight: 800;
      font-size: 24px;
      display: grid;
      place-items: center;
      box-shadow: 0 8px 20px rgba(79, 70, 229, 0.3);
    }
    h1 {
      margin: 0 0 8px;
      font-size: 28px;
      font-weight: 800;
      letter-spacing: -0.025em;
      background: linear-gradient(135deg, #4f46e5 0%, #7c3aed 100%);
      -webkit-background-clip: text;
      -webkit-text-fill-color: transparent;
      background-clip: text;
    }
    .desc {
      margin: 0 auto 20px;
      max-width: 420px;
      font-size: 15px;
      line-height: 1.6;
      color: #52506b;
    }
    .status {
      display: inline-flex;
      align-items: center;
      gap: 8px;
      padding: 6px 14px;
      border-radius: 999px;
      background: #ecfdf3;
      border: 1px solid #bbf7d0;
      color: #15803d;
      font-size: 13px;
      font-weight: 600;
      margin-bottom: 26px;
    }
    .dot {
      width: 8px;
      height: 8px;
      border-radius: 999px;
      background: #22c55e;
      box-shadow: 0 0 0 3px rgba(34, 197, 94, 0.22);
    }
    .actions {
      display: flex;
      gap: 12px;
      justify-content: center;
      flex-wrap: wrap;
    }
    .btn {
      display: inline-flex;
      align-items: center;
      justify-content: center;
      padding: 11px 20px;
      border-radius: 10px;
      font-size: 14px;
      font-weight: 600;
      text-decoration: none;
      transition: transform 140ms ease, box-shadow 140ms ease;
    }
    .btn:hover { transform: translateY(-1px); }
    .btn-primary {
      background: linear-gradient(135deg, #4f46e5 0%, #7c3aed 100%);
      color: #ffffff;
      box-shadow: 0 6px 18px rgba(79, 70, 229, 0.28);
    }
    .btn-secondary {
      background: #f8f7fd;
      color: #3730a3;
      border: 1px solid #d7d3ee;
    }
    .foot {
      margin-top: 22px;
      font-size: 12.5px;
      color: #7b7996;
    }
    .foot a {
      color: #4f46e5;
      text-decoration: none;
      font-weight: 500;
    }
    @media (max-width: 480px) {
      .card { padding: 28px 20px; }
      .btn { width: 100%; }
    }
  </style>
</head>
<body>
  <main class="card">
    <div class="mark">C</div>
    <h1>CloudDesk</h1>
    <p class="desc">
      Agentic RAG document management and knowledge discovery platform for PDF
      and DOCX files, with verified page and section citations.
    </p>
    <div class="status"><span class="dot"></span>API is running</div>
    <div class="actions">
      <a class="btn btn-primary" href="https://clouddesk-l948.onrender.com">Open CloudDesk App</a>
    </div>
    <div class="foot">
      Version 1.0.0
    </div>
  </main>
</body>
</html>"""


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def root() -> str:
    return HOME_PAGE_HTML


@app.get("/api/v1/health", tags=["Health"], summary="Check API, database, Cloudinary, and pgvector health")
def health_check() -> dict:
    db_ok = check_db_connection()
    return {
        "status": "ok" if db_ok else "degraded",
        "database": "connected" if db_ok else "unreachable",
        "cloudinary": "configured" if cloudinary_service.is_configured() else "not_configured",
        "vector_store": "pgvector",
        "indexed_chunks": vector_store.count() if db_ok else 0,
    }


# ---------------------------------------------------------------------------
# Authentication
# ---------------------------------------------------------------------------
@app.post("/api/v1/auth/register", status_code=status.HTTP_201_CREATED, tags=["Auth"], summary="Register a new user account")
def register(payload: RegisterRequest, db: Session = Depends(get_db)) -> dict:
    email = payload.email.strip().lower()
    if db.query(User).filter(User.email == email).first():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="An account with this email already exists.",
        )

    user = User(
        full_name=payload.full_name.strip(),
        email=email,
        password_hash=hash_password(payload.password),
        role="user",
    )
    db.add(user)
    db.commit()
    db.refresh(user)
    return _user_dict(user)


@app.post("/api/v1/auth/login", tags=["Auth"], summary="Log in and receive a JWT access token")
def login(payload: LoginRequest, db: Session = Depends(get_db)) -> dict:
    email = payload.email.strip().lower()
    user = db.query(User).filter(User.email == email).first()
    if user is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid email or password.",
        )
    if not user.password_hash:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="This account uses Google sign-in. Select Continue with Google.",
        )
    if not verify_password(payload.password, user.password_hash):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid email or password.",
        )

    token = create_access_token(user.id, user.email, user.role)
    return {
        "access_token": token,
        "token_type": "bearer",
        "user": _user_dict(user),
    }


@app.post("/api/v1/auth/google", tags=["Auth"], summary="Sign in or register with a verified Google ID token")
def google_auth(payload: GoogleAuthRequest, db: Session = Depends(get_db)) -> dict:
    try:
        info = verify_google_id_token(payload.id_token)
    except RuntimeError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Could not verify Google sign-in token. Please try again.",
        ) from exc

    sub = info["sub"]
    email = info["email"]
    full_name = info["full_name"]

    # 1. Returning Google user (already linked by Google sub)
    user = db.query(User).filter(User.google_sub == sub).first()
    if user is None:
        # 2. Check if an account with the same email already exists
        existing_by_email = db.query(User).filter(User.email == email).first()
        if existing_by_email is not None:
            if existing_by_email.google_sub and existing_by_email.google_sub != sub:
                raise HTTPException(
                    status_code=status.HTTP_409_CONFLICT,
                    detail="This email is already linked to a different Google account.",
                )
            # Ask for existing password once before linking Google to a password account
            if existing_by_email.password_hash:
                if not payload.password:
                    return JSONResponse(
                        status_code=status.HTTP_409_CONFLICT,
                        content={
                            "detail": "An account with this email already exists. Enter your password once to link Google.",
                            "needs_password_link": True,
                            "email": email,
                        },
                    )
                if not verify_password(payload.password, existing_by_email.password_hash):
                    raise HTTPException(
                        status_code=status.HTTP_401_UNAUTHORIZED,
                        detail="Incorrect password. Please try again to link Google.",
                    )
            existing_by_email.google_sub = sub
            db.commit()
            db.refresh(existing_by_email)
            user = existing_by_email
        else:
            # 3. New Google user — create account without a password
            user = User(
                full_name=full_name,
                email=email,
                password_hash=None,
                google_sub=sub,
                role="user",
            )
            db.add(user)
            db.commit()
            db.refresh(user)

    token = create_access_token(user.id, user.email, user.role)
    return {
        "access_token": token,
        "token_type": "bearer",
        "user": _user_dict(user),
    }


RESET_TOKEN_EXPIRE_MINUTES = 30
RESET_RATE_LIMIT_MAX = 3
RESET_RATE_LIMIT_WINDOW_SECONDS = 900  # 15 minutes
FORGOT_PASSWORD_GENERIC_MESSAGE = (
    "If an account exists for that email, we sent a password reset link. "
    "Check your inbox and spam folder."
)
_reset_rate_buckets: dict[str, list[float]] = {}


def _hash_reset_token(raw_token: str) -> str:
    return hashlib.sha256(raw_token.encode("utf-8")).hexdigest()


def _check_reset_rate_limit(key: str) -> None:
    now = time.monotonic()
    cutoff = now - RESET_RATE_LIMIT_WINDOW_SECONDS
    recent = [ts for ts in _reset_rate_buckets.get(key, []) if ts >= cutoff]
    if len(recent) >= RESET_RATE_LIMIT_MAX:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Too many reset requests. Please wait a few minutes and try again.",
        )
    recent.append(now)
    _reset_rate_buckets[key] = recent


@app.post("/api/v1/auth/forgot-password", tags=["Auth"], summary="Request a password reset email link")
def forgot_password(
    payload: ForgotPasswordRequest,
    request: Request,
    db: Session = Depends(get_db),
) -> dict:
    email = payload.email.strip().lower()
    client_ip = request.client.host if request.client else "unknown"
    _check_reset_rate_limit(f"ip:{client_ip}")
    _check_reset_rate_limit(f"email:{email}")

    user = db.query(User).filter(User.email == email).first()
    if user is not None:
        now = datetime.now(timezone.utc)
        # Invalidate any earlier unused reset tokens for this user
        db.query(PasswordResetToken).filter(
            PasswordResetToken.user_id == user.id,
            PasswordResetToken.used_at.is_(None),
        ).update({"used_at": now}, synchronize_session=False)

        raw_token = secrets.token_urlsafe(32)
        db.add(
            PasswordResetToken(
                user_id=user.id,
                token_hash=_hash_reset_token(raw_token),
                expires_at=now + timedelta(minutes=RESET_TOKEN_EXPIRE_MINUTES),
            )
        )
        db.commit()

        reset_link = f"{get_frontend_url()}/?reset_token={raw_token}"
        try:
            send_password_reset_email(
                to_email=user.email,
                full_name=user.full_name,
                reset_link=reset_link,
            )
        except RuntimeError:
            # Never reveal email existence or Brevo failure details to caller
            pass

    return {"message": FORGOT_PASSWORD_GENERIC_MESSAGE}


@app.post("/api/v1/auth/reset-password", tags=["Auth"], summary="Set a new password using a single-use reset token")
def reset_password(payload: ResetPasswordRequest, db: Session = Depends(get_db)) -> dict:
    token_hash = _hash_reset_token(payload.token.strip())
    record = (
        db.query(PasswordResetToken)
        .filter(PasswordResetToken.token_hash == token_hash)
        .first()
    )
    if record is None or record.used_at is not None:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="This reset link is invalid or has already been used.",
        )

    now = datetime.now(timezone.utc)
    expires_at = record.expires_at
    if expires_at.tzinfo is None:
        expires_at = expires_at.replace(tzinfo=timezone.utc)
    if now > expires_at:
        record.used_at = now
        db.commit()
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="This reset link has expired. Please request a new one.",
        )

    user = db.get(User, record.user_id)
    if user is None:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="This reset link is invalid.",
        )

    user.password_hash = hash_password(payload.new_password)
    record.used_at = now
    db.commit()
    return {"message": "Your password has been updated. You can now sign in."}


@app.get("/api/v1/auth/me", tags=["Auth"], summary="Get the current logged-in user profile")
def me(current_user: User = Depends(get_current_user)) -> dict:
    return _user_dict(current_user)


# ---------------------------------------------------------------------------
# Folders
# ---------------------------------------------------------------------------
@app.get("/api/v1/folders", tags=["Folders"], summary="List all folders for the current user")
def list_folders(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> list[dict]:
    folders = (
        db.query(Folder)
        .filter(Folder.user_id == current_user.id)
        .order_by(Folder.name.asc())
        .all()
    )
    docs = db.query(Document.folder_id).filter(Document.user_id == current_user.id).all()
    counts: dict[str, int] = {}
    for (fid,) in docs:
        if fid:
            counts[fid] = counts.get(fid, 0) + 1

    return [
        {
            "id": f.id,
            "name": f.name,
            "parent_id": f.parent_id,
            "document_count": counts.get(f.id, 0),
            "created_at": f.created_at.isoformat() if f.created_at else None,
        }
        for f in folders
    ]


@app.post("/api/v1/folders", status_code=status.HTTP_201_CREATED, tags=["Folders"], summary="Create a new folder")
def create_folder(
    payload: FolderCreate,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> dict:
    if payload.parent_id:
        parent = (
            db.query(Folder)
            .filter(Folder.id == payload.parent_id, Folder.user_id == current_user.id)
            .first()
        )
        if parent is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Parent folder not found.")

    folder = Folder(
        user_id=current_user.id,
        name=payload.name.strip(),
        parent_id=payload.parent_id,
    )
    db.add(folder)
    db.commit()
    db.refresh(folder)
    return {
        "id": folder.id,
        "name": folder.name,
        "parent_id": folder.parent_id,
        "document_count": 0,
        "created_at": folder.created_at.isoformat() if folder.created_at else None,
    }


@app.patch("/api/v1/folders/{folder_id}", tags=["Folders"], summary="Rename or move a folder")
def update_folder(
    folder_id: str,
    payload: FolderUpdate,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> dict:
    folder = (
        db.query(Folder)
        .filter(Folder.id == folder_id, Folder.user_id == current_user.id)
        .first()
    )
    if folder is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Folder not found.")

    if payload.name is not None:
        folder.name = payload.name.strip()
    if "parent_id" in payload.model_fields_set:
        folder.parent_id = payload.parent_id

    db.commit()
    db.refresh(folder)
    doc_count = (
        db.query(Document)
        .filter(Document.user_id == current_user.id, Document.folder_id == folder.id)
        .count()
    )
    return {
        "id": folder.id,
        "name": folder.name,
        "parent_id": folder.parent_id,
        "document_count": doc_count,
        "created_at": folder.created_at.isoformat() if folder.created_at else None,
    }


@app.delete("/api/v1/folders/{folder_id}", status_code=status.HTTP_204_NO_CONTENT, tags=["Folders"], summary="Delete a folder")
def delete_folder(
    folder_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> None:
    folder = (
        db.query(Folder)
        .filter(Folder.id == folder_id, Folder.user_id == current_user.id)
        .first()
    )
    if folder is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Folder not found.")
    db.delete(folder)
    db.commit()


# ---------------------------------------------------------------------------
# Documents
# ---------------------------------------------------------------------------
@app.post("/api/v1/documents/upload", status_code=status.HTTP_201_CREATED, tags=["Documents"], summary="Upload a PDF or DOCX (max 10 MB) and index chunks")
async def upload_document(
    file: UploadFile = File(...),
    folder_id: Optional[str] = Query(default=None),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> dict:
    if not file.filename:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="No file name provided. Please select a PDF or DOCX file.",
        )

    original_name = Path(file.filename).name
    extension = Path(original_name).suffix.lower()
    if extension not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                f"Unsupported file type '{extension or 'unknown'}'. "
                "Only PDF (.pdf) and Word (.docx) files are allowed."
            ),
        )

    if folder_id:
        folder = (
            db.query(Folder)
            .filter(Folder.id == folder_id, Folder.user_id == current_user.id)
            .first()
        )
        if folder is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Folder not found.")

    document_id = str(uuid4())
    temp_path = TMP_UPLOAD_DIR / f"{document_id}{extension}"

    total_bytes = 0
    try:
        with temp_path.open("wb") as out_file:
            while True:
                chunk = await file.read(CHUNK_SIZE_BYTES)
                if not chunk:
                    break
                total_bytes += len(chunk)
                if total_bytes > MAX_FILE_SIZE_BYTES:
                    out_file.close()
                    temp_path.unlink(missing_ok=True)
                    raise HTTPException(
                        status_code=status.HTTP_400_BAD_REQUEST,
                        detail=f"File is too large. Maximum allowed size is {MAX_FILE_SIZE_MB} MB.",
                    )
                out_file.write(chunk)
    finally:
        await file.close()

    if total_bytes == 0:
        temp_path.unlink(missing_ok=True)
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="The uploaded file is empty. Please upload a valid PDF or DOCX file.",
        )

    file_type = extension.lstrip(".")

    # 1. Upload original file to Cloudinary
    cloud_public_id = ""
    cloud_url = ""
    try:
        cloud_public_id, cloud_url = cloudinary_service.upload_raw_file(
            temp_path, f"{current_user.id}/{document_id}"
        )
    except Exception as exc:
        temp_path.unlink(missing_ok=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Cloud storage upload failed: {exc}",
        ) from exc

    # 2. Save document row first as 'processing' (marked 'ready' ONLY after ALL chunks are embedded)
    doc = Document(
        id=document_id,
        user_id=current_user.id,
        folder_id=folder_id,
        file_name=original_name,
        file_type=file_type,
        file_size_bytes=total_bytes,
        cloudinary_public_id=cloud_public_id,
        cloudinary_url=cloud_url,
        page_count=None,
        section_count=None,
        chunk_count=0,
        status="processing",
        error_message=None,
    )
    db.add(doc)
    db.commit()
    db.refresh(doc)

    # 3. Extract text, chunk with page/section tags, embed with Gemini, and save atomically in pgvector
    try:
        units, page_count, section_count = extract_document(temp_path, file_type)
        if not units:
            doc.status = "failed"
            doc.error_message = "No readable text found in this document (scanned image PDFs are not supported)."
        else:
            chunks = chunk_units(
                units=units,
                document_id=document_id,
                file_name=original_name,
                file_type=file_type,
            )
            saved_count = vector_store.add_chunks(chunks, user_id=current_user.id)
            doc.page_count = page_count
            doc.section_count = section_count
            doc.chunk_count = saved_count
            doc.status = "ready"
            doc.error_message = None
    except Exception as exc:
        doc.status = "failed"
        doc.chunk_count = 0
        doc.error_message = f"Failed to extract or index document: {exc}"
    finally:
        temp_path.unlink(missing_ok=True)

    db.commit()
    db.refresh(doc)
    return _doc_dict(doc)


@app.get("/api/v1/documents", tags=["Documents"], summary="List and filter the current user’s documents")
def list_documents(
    folder_id: Optional[str] = Query(default=None),
    file_type: Optional[str] = Query(default=None),
    search: Optional[str] = Query(default=None),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> list[dict]:
    query = db.query(Document).filter(Document.user_id == current_user.id)

    if folder_id:
        if folder_id == "root":
            query = query.filter(Document.folder_id.is_(None))
        else:
            query = query.filter(Document.folder_id == folder_id)

    if file_type:
        normalized = file_type.lower().lstrip(".")
        if normalized not in {"pdf", "docx"}:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Invalid file_type filter. Use 'pdf' or 'docx'.",
            )
        query = query.filter(Document.file_type == normalized)

    if search:
        query = query.filter(Document.file_name.ilike(f"%{search}%"))

    docs = query.order_by(Document.created_at.desc()).all()
    return [_doc_dict(d) for d in docs]


@app.get("/api/v1/documents/{document_id}", tags=["Documents"], summary="Get metadata for one document")
def get_document(
    document_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> dict:
    doc = (
        db.query(Document)
        .filter(Document.id == document_id, Document.user_id == current_user.id)
        .first()
    )
    if doc is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Document not found.")
    return _doc_dict(doc)


@app.patch("/api/v1/documents/{document_id}", tags=["Documents"], summary="Rename or move a document between folders")
def update_document(
    document_id: str,
    payload: DocumentUpdate,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> dict:
    doc = (
        db.query(Document)
        .filter(Document.id == document_id, Document.user_id == current_user.id)
        .first()
    )
    if doc is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Document not found.")
    if payload.file_name is not None:
        doc.file_name = payload.file_name.strip()
    if "folder_id" in payload.model_fields_set:
        if payload.folder_id:
            folder = (
                db.query(Folder)
                .filter(Folder.id == payload.folder_id, Folder.user_id == current_user.id)
                .first()
            )
            if folder is None:
                raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Folder not found.")
        doc.folder_id = payload.folder_id
    db.commit()
    db.refresh(doc)
    return _doc_dict(doc)


@app.get("/api/v1/documents/{document_id}/download", tags=["Documents"], summary="Get the Cloudinary download URL for a document")
def download_document(
    document_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> dict:
    doc = (
        db.query(Document)
        .filter(Document.id == document_id, Document.user_id == current_user.id)
        .first()
    )
    if doc is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Document not found.")
    return {"file_name": doc.file_name, "download_url": doc.cloudinary_url}


@app.get("/api/v1/documents/{document_id}/chunks", tags=["Documents"], summary="Inspect indexed ChromaDB chunks for a document")
def get_document_chunks(
    document_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> list[dict]:
    doc = (
        db.query(Document)
        .filter(Document.id == document_id, Document.user_id == current_user.id)
        .first()
    )
    if doc is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Document not found.")
    return vector_store.get_document_chunks(document_id, user_id=current_user.id)


@app.delete("/api/v1/documents/{document_id}", status_code=status.HTTP_204_NO_CONTENT, tags=["Documents"], summary="Delete a document from DB, Cloudinary, and ChromaDB")
def delete_document(
    document_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> None:
    doc = (
        db.query(Document)
        .filter(Document.id == document_id, Document.user_id == current_user.id)
        .first()
    )
    if doc is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Document not found.")

    vector_store.delete_document_chunks(document_id)
    cloudinary_service.delete_raw_file(doc.cloudinary_public_id)
    db.delete(doc)
    db.commit()


# ---------------------------------------------------------------------------
# Chat, Agentic RAG & Knowledge Discovery
# ---------------------------------------------------------------------------
def _raise_friendly_ai_error(exc: Exception) -> None:
    """Never expose raw Gemini error JSON to users."""
    if isinstance(exc, LLMTimeoutError):
        raise HTTPException(status_code=status.HTTP_504_GATEWAY_TIMEOUT, detail=str(exc)) from exc
    if isinstance(exc, LLMServiceUnavailableError):
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=FRIENDLY_BUSY_MESSAGE) from exc
    if isinstance(exc, RuntimeError):
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc
    raise HTTPException(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        detail="Something went wrong while contacting the AI service. Please try again.",
    ) from exc


@app.post("/api/v1/chat", tags=["Chat"], summary="Ask a grounded question across all ready documents")
def chat_with_documents(
    payload: ChatRequest,
    current_user: User = Depends(get_current_user),
) -> dict:
    try:
        result = answer_question(
            question=payload.question,
            store=vector_store,
            document_ids=payload.document_ids,
            user_id=current_user.id,
            top_k=payload.top_k,
        )
        return {"question": payload.question, **result}
    except Exception as exc:
        _raise_friendly_ai_error(exc)


@app.post("/api/v1/agent/chat", tags=["Agent"], summary="Run the agentic Plan → Search → Check → Retry workflow")
def agent_chat(
    payload: AgentChatRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> dict:
    user_docs = [_doc_dict(d) for d in db.query(Document).filter(Document.user_id == current_user.id).all()]
    allowed_ids = {d["id"] for d in user_docs}
    scoped_ids = [did for did in payload.document_ids if did in allowed_ids] if payload.document_ids else None

    try:
        return {
            "question": payload.question,
            **run_agent(
                question=payload.question,
                store=vector_store,
                documents=user_docs,
                document_ids=scoped_ids,
                user_id=current_user.id,
                max_retries=payload.max_retries,
            ),
        }
    except Exception as exc:
        _raise_friendly_ai_error(exc)


@app.post("/api/v1/ai/summarize", tags=["AI Tools"], summary="Generate a brief or detailed summary of a document")
def ai_summarize(
    payload: SummarizeRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> dict:
    doc = (
        db.query(Document)
        .filter(Document.id == payload.document_id, Document.user_id == current_user.id)
        .first()
    )
    if doc is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Document not found.")

    try:
        res = summarize_document(doc.id, store=vector_store, style=payload.style, user_id=current_user.id)
    except Exception as exc:
        _raise_friendly_ai_error(exc)
    insight = DocumentInsight(
        user_id=current_user.id,
        document_id=doc.id,
        insight_type="summary",
        source_document_ids=[doc.id],
        result=res,
    )
    db.add(insight)
    db.commit()
    return {"insight_id": insight.id, **res}


@app.post("/api/v1/ai/extract", tags=["AI Tools"], summary="Extract structured key facts with citations")
def ai_extract(
    payload: ExtractRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> dict:
    doc = (
        db.query(Document)
        .filter(Document.id == payload.document_id, Document.user_id == current_user.id)
        .first()
    )
    if doc is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Document not found.")

    try:
        res = extract_key_info(doc.id, store=vector_store, focus=payload.focus, user_id=current_user.id)
    except Exception as exc:
        _raise_friendly_ai_error(exc)
    insight = DocumentInsight(
        user_id=current_user.id,
        document_id=doc.id,
        insight_type="key_info",
        source_document_ids=[doc.id],
        result=res,
    )
    db.add(insight)
    db.commit()
    return {"insight_id": insight.id, **res}


@app.post("/api/v1/ai/compare", tags=["AI Tools"], summary="Compare 2 to 5 documents side by side")
def ai_compare(
    payload: CompareRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> dict:
    docs = (
        db.query(Document)
        .filter(Document.user_id == current_user.id, Document.id.in_(payload.document_ids))
        .all()
    )
    if len(docs) != len(set(payload.document_ids)):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="One or more documents were not found.",
        )

    try:
        res = compare_documents(payload.document_ids, store=vector_store, focus=payload.focus, user_id=current_user.id)
    except Exception as exc:
        _raise_friendly_ai_error(exc)
    insight = DocumentInsight(
        user_id=current_user.id,
        document_id=None,
        insight_type="comparison",
        source_document_ids=payload.document_ids,
        result=res,
    )
    db.add(insight)
    db.commit()
    return {"insight_id": insight.id, **res}


@app.get("/api/v1/insights", tags=["AI Tools"], summary="List saved summaries, extractions, and comparisons")
def list_insights(
    insight_type: Optional[str] = Query(default=None),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> list[dict]:
    query = db.query(DocumentInsight).filter(DocumentInsight.user_id == current_user.id)
    if insight_type:
        query = query.filter(DocumentInsight.insight_type == insight_type)
    rows = query.order_by(DocumentInsight.created_at.desc()).all()
    return [
        {
            "id": r.id,
            "document_id": r.document_id,
            "insight_type": r.insight_type,
            "source_document_ids": r.source_document_ids,
            "result": r.result,
            "created_at": r.created_at.isoformat() if r.created_at else None,
        }
        for r in rows
    ]


# ---------------------------------------------------------------------------
# Chat Sessions (stored in PostgreSQL)
# ---------------------------------------------------------------------------
@app.post("/api/v1/chat/sessions", status_code=status.HTTP_201_CREATED, tags=["Chat Sessions"], summary="Create a new chat session")
def create_chat_session(
    payload: ChatSessionCreate,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> dict:
    session = ChatSession(user_id=current_user.id, title=payload.title.strip())
    db.add(session)
    db.commit()
    db.refresh(session)
    return {
        "id": session.id,
        "title": session.title,
        "created_at": session.created_at.isoformat() if session.created_at else None,
    }


@app.get("/api/v1/chat/sessions", tags=["Chat Sessions"], summary="List chat sessions for the current user")
def list_chat_sessions(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> list[dict]:
    rows = (
        db.query(ChatSession)
        .filter(ChatSession.user_id == current_user.id)
        .order_by(ChatSession.updated_at.desc())
        .all()
    )
    return [
        {
            "id": r.id,
            "title": r.title,
            "created_at": r.created_at.isoformat() if r.created_at else None,
            "updated_at": r.updated_at.isoformat() if r.updated_at else None,
        }
        for r in rows
    ]


@app.delete("/api/v1/chat/sessions/{session_id}", status_code=status.HTTP_204_NO_CONTENT, tags=["Chat Sessions"], summary="Delete a chat session")
def delete_chat_session(
    session_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> None:
    session = (
        db.query(ChatSession)
        .filter(ChatSession.id == session_id, ChatSession.user_id == current_user.id)
        .first()
    )
    if session is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Chat session not found.")
    db.delete(session)
    db.commit()
