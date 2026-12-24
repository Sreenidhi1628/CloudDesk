"""CloudDesk Backend — Phase 7: Auth, PostgreSQL, Cloudinary & Agentic RAG.

All user data (accounts, folders, document metadata, chunk previews, chat
history, and cached insights) lives in PostgreSQL. Original PDF and DOCX files
live in Cloudinary. Vectors live in ChromaDB with strict per-user filtering so
every user sees only their own documents and answers.
"""

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional
from uuid import uuid4

from fastapi import Depends, FastAPI, File, HTTPException, Query, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, Field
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
    User,
    check_db_connection,
    get_db,
    init_db,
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


app = FastAPI(
    title="CloudDesk API",
    version="1.0.0",
    description="Agentic RAG document management platform with Auth, PostgreSQL, Cloudinary, ChromaDB, and Gemini.",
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
    full_name: str = Field(..., min_length=1, max_length=120)
    email: str = Field(..., min_length=3, max_length=255)
    password: str = Field(..., min_length=6, max_length=128)


class LoginRequest(BaseModel):
    email: str
    password: str


class FolderCreate(BaseModel):
    name: str = Field(..., min_length=1, max_length=120)
    parent_id: Optional[str] = None


class FolderUpdate(BaseModel):
    name: Optional[str] = Field(default=None, min_length=1, max_length=120)
    parent_id: Optional[str] = None


class DocumentUpdate(BaseModel):
    file_name: Optional[str] = Field(default=None, min_length=1, max_length=255)
    folder_id: Optional[str] = None


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)
    document_ids: Optional[list[str]] = None
    top_k: int = Field(default=5, ge=1, le=12)


class AgentChatRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)
    document_ids: Optional[list[str]] = None
    max_retries: int = Field(default=MAX_SEARCH_RETRIES, ge=0, le=3)


class SummarizeRequest(BaseModel):
    document_id: str
    style: str = Field(default="brief", pattern="^(brief|detailed)$")


class ExtractRequest(BaseModel):
    document_id: str
    focus: Optional[str] = None


class CompareRequest(BaseModel):
    document_ids: list[str] = Field(..., min_length=2, max_length=5)
    focus: Optional[str] = None


class ChatSessionCreate(BaseModel):
    title: str = Field(default="New Chat", min_length=1, max_length=160)


# ---------------------------------------------------------------------------
# Health & Root
# ---------------------------------------------------------------------------
@app.get("/", tags=["Health"])
def root() -> dict:
    return {
        "name": "CloudDesk API",
        "status": "running",
        "health": "/api/v1/health",
        "docs": "/docs",
    }


@app.get("/api/v1/health", tags=["Health"])
def health_check() -> dict:
    db_ok = check_db_connection()
    return {
        "status": "ok" if db_ok else "degraded",
        "database": "connected" if db_ok else "unreachable",
        "cloudinary": "configured" if cloudinary_service.is_configured() else "not_configured",
        "chromadb_chunks": vector_store.count(),
    }


# ---------------------------------------------------------------------------
# Authentication
# ---------------------------------------------------------------------------
@app.post("/api/v1/auth/register", status_code=status.HTTP_201_CREATED, tags=["Auth"])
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


@app.post("/api/v1/auth/login", tags=["Auth"])
def login(payload: LoginRequest, db: Session = Depends(get_db)) -> dict:
    email = payload.email.strip().lower()
    user = db.query(User).filter(User.email == email).first()
    if user is None or not verify_password(payload.password, user.password_hash):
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


@app.get("/api/v1/auth/me", tags=["Auth"])
def me(current_user: User = Depends(get_current_user)) -> dict:
    return _user_dict(current_user)


# ---------------------------------------------------------------------------
# Folders
# ---------------------------------------------------------------------------
@app.get("/api/v1/folders", tags=["Folders"])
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


@app.post("/api/v1/folders", status_code=status.HTTP_201_CREATED, tags=["Folders"])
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


@app.patch("/api/v1/folders/{folder_id}", tags=["Folders"])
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


@app.delete("/api/v1/folders/{folder_id}", status_code=status.HTTP_204_NO_CONTENT, tags=["Folders"])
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
@app.post("/api/v1/documents/upload", status_code=status.HTTP_201_CREATED, tags=["Documents"])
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

    # 2. Extract text, chunk with page/section tags, and index into ChromaDB
    page_count: Optional[int] = None
    section_count: Optional[int] = None
    chunk_count = 0
    doc_status = "ready"
    error_message: Optional[str] = None
    chunks: list[dict] = []

    try:
        units, page_count, section_count = extract_document(temp_path, file_type)
        if not units:
            doc_status = "failed"
            error_message = "No readable text found in this document (scanned image PDFs are not supported)."
        else:
            chunks = chunk_units(
                units=units,
                document_id=document_id,
                file_name=original_name,
                file_type=file_type,
            )
            vector_store.add_chunks(chunks, user_id=current_user.id)
            chunk_count = len(chunks)
    except Exception as exc:
        doc_status = "failed"
        error_message = f"Failed to extract or index document: {exc}"
    finally:
        temp_path.unlink(missing_ok=True)

    # 3. Persist metadata and chunk previews in PostgreSQL
    doc = Document(
        id=document_id,
        user_id=current_user.id,
        folder_id=folder_id,
        file_name=original_name,
        file_type=file_type,
        file_size_bytes=total_bytes,
        cloudinary_public_id=cloud_public_id,
        cloudinary_url=cloud_url,
        page_count=page_count,
        section_count=section_count,
        chunk_count=chunk_count,
        status=doc_status,
        error_message=error_message,
    )
    db.add(doc)
    for ch in chunks:
        db.add(
            DocumentChunk(
                document_id=document_id,
                chroma_id=ch["chroma_id"],
                chunk_index=ch["chunk_index"],
                page_number=ch["page_number"],
                section_title=ch["section_title"] or None,
                content_preview=ch["text"],
            )
        )
    db.commit()
    db.refresh(doc)
    return _doc_dict(doc)


@app.get("/api/v1/documents", tags=["Documents"])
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


@app.get("/api/v1/documents/{document_id}", tags=["Documents"])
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


@app.patch("/api/v1/documents/{document_id}", tags=["Documents"])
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


@app.get("/api/v1/documents/{document_id}/download", tags=["Documents"])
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


@app.get("/api/v1/documents/{document_id}/chunks", tags=["Documents"])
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


@app.delete("/api/v1/documents/{document_id}", status_code=status.HTTP_204_NO_CONTENT, tags=["Documents"])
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
@app.post("/api/v1/chat", tags=["Chat"])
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
    except RuntimeError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=f"Chat failed: {exc}") from exc


@app.post("/api/v1/agent/chat", tags=["Agent"])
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
    except RuntimeError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=f"Agent failed: {exc}") from exc


@app.post("/api/v1/ai/summarize", tags=["AI Tools"])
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

    res = summarize_document(doc.id, store=vector_store, style=payload.style, user_id=current_user.id)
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


@app.post("/api/v1/ai/extract", tags=["AI Tools"])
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

    res = extract_key_info(doc.id, store=vector_store, focus=payload.focus, user_id=current_user.id)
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


@app.post("/api/v1/ai/compare", tags=["AI Tools"])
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

    res = compare_documents(payload.document_ids, store=vector_store, focus=payload.focus, user_id=current_user.id)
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


@app.get("/api/v1/insights", tags=["AI Tools"])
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
@app.post("/api/v1/chat/sessions", status_code=status.HTTP_201_CREATED, tags=["Chat Sessions"])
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


@app.get("/api/v1/chat/sessions", tags=["Chat Sessions"])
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


@app.delete("/api/v1/chat/sessions/{session_id}", status_code=status.HTTP_204_NO_CONTENT, tags=["Chat Sessions"])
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
