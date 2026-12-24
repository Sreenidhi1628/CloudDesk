"""CloudDesk Backend — Phase 3: Upload, Text Extraction, Chunking & ChromaDB.

Uploads PDF and DOCX files locally into backend/uploads/, extracts text page by
page (PDF) or section by section (DOCX), splits it into overlapping chunks with
source metadata, stores vectors in ChromaDB, and keeps document metadata in
backend/documents.json.
"""

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Optional
from uuid import uuid4

from fastapi import FastAPI, File, HTTPException, Query, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from services.agent_service import (
    MAX_SEARCH_RETRIES,
    compare_documents,
    extract_key_info,
    run_agent,
    summarize_document,
)
from services.chunker_service import chunk_units
from services.parser_service import extract_document
from services.rag_service import answer_question
from services.vector_service import vector_store

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
UPLOAD_DIR = BASE_DIR / "uploads"
METADATA_FILE = BASE_DIR / "documents.json"
FOLDERS_FILE = BASE_DIR / "folders.json"

ALLOWED_EXTENSIONS = {".pdf", ".docx"}
MAX_FILE_SIZE_MB = 10
MAX_FILE_SIZE_BYTES = MAX_FILE_SIZE_MB * 1024 * 1024  # 10 MB
CHUNK_SIZE_BYTES = 1024 * 1024  # Read uploads in 1 MB chunks

# Make sure storage locations exist when the app starts
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
if not METADATA_FILE.exists():
    METADATA_FILE.write_text("[]", encoding="utf-8")
if not FOLDERS_FILE.exists():
    FOLDERS_FILE.write_text("[]", encoding="utf-8")

# ---------------------------------------------------------------------------
# FastAPI App
# ---------------------------------------------------------------------------
app = FastAPI(
    title="CloudDesk API",
    version="0.2.0",
    description="CloudDesk backend for document upload, parsing, chunking, and ChromaDB indexing.",
)

# Allow local React dev server later (keeps CORS simple for development)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Helper Functions for JSON Metadata Storage
# ---------------------------------------------------------------------------
def load_documents() -> list[dict]:
    """Read the list of document metadata records from documents.json."""
    if not METADATA_FILE.exists():
        return []
    raw = METADATA_FILE.read_text(encoding="utf-8").strip()
    if not raw:
        return []
    return json.loads(raw)


def save_documents(documents: list[dict]) -> None:
    """Write the list of document metadata records back to documents.json."""
    METADATA_FILE.write_text(json.dumps(documents, indent=2), encoding="utf-8")


def load_folders() -> list[dict]:
    if not FOLDERS_FILE.exists():
        return []
    raw = FOLDERS_FILE.read_text(encoding="utf-8").strip()
    return json.loads(raw) if raw else []


def save_folders(folders: list[dict]) -> None:
    FOLDERS_FILE.write_text(json.dumps(folders, indent=2), encoding="utf-8")


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------
@app.get("/api/v1/health", tags=["Health"])
def health_check() -> dict:
    """Simple check to confirm the API and ChromaDB store are running."""
    return {
        "status": "ok",
        "phase": 3,
        "upload_dir": str(UPLOAD_DIR.name),
        "document_count": len(load_documents()),
        "chromadb_chunks": vector_store.count(),
    }


@app.post(
    "/api/v1/documents/upload",
    status_code=status.HTTP_201_CREATED,
    tags=["Documents"],
)
async def upload_document(
    file: UploadFile = File(...),
    folder_id: Optional[str] = Query(default=None, description="Optional folder ID"),
) -> dict:
    """Upload a PDF or DOCX file (max 10 MB), save it locally, and record its details."""
    if not file.filename:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="No file name provided. Please select a PDF or DOCX file.",
        )

    # Use only the base file name so folder paths in filenames cannot escape uploads/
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

    document_id = str(uuid4())
    stored_name = f"{document_id}{extension}"
    stored_path = UPLOAD_DIR / stored_name

    # Stream file to disk in 1 MB chunks and stop immediately if it exceeds 10 MB
    total_bytes = 0
    try:
        with stored_path.open("wb") as out_file:
            while True:
                chunk = await file.read(CHUNK_SIZE_BYTES)
                if not chunk:
                    break
                total_bytes += len(chunk)
                if total_bytes > MAX_FILE_SIZE_BYTES:
                    out_file.close()
                    stored_path.unlink(missing_ok=True)
                    raise HTTPException(
                        status_code=status.HTTP_400_BAD_REQUEST,
                        detail=(
                            f"File is too large. Maximum allowed size is {MAX_FILE_SIZE_MB} MB."
                        ),
                    )
                out_file.write(chunk)
    except HTTPException:
        raise
    except OSError as exc:
        stored_path.unlink(missing_ok=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to save file on server: {exc}",
        ) from exc
    finally:
        await file.close()

    if total_bytes == 0:
        stored_path.unlink(missing_ok=True)
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="The uploaded file is empty. Please upload a valid PDF or DOCX file.",
        )

    now_iso = datetime.now(timezone.utc).isoformat()
    file_type = extension.lstrip(".")

    # Extract text, split into chunks with page/section tags, and index in ChromaDB
    page_count: Optional[int] = None
    section_count: Optional[int] = None
    chunk_count = 0
    doc_status = "ready"
    error_message: Optional[str] = None

    try:
        units, page_count, section_count = extract_document(stored_path, file_type)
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
            vector_store.add_chunks(chunks)
            chunk_count = len(chunks)
    except Exception as exc:
        doc_status = "failed"
        error_message = f"Failed to extract or index document: {exc}"

    record = {
        "id": document_id,
        "file_name": original_name,
        "stored_name": stored_name,
        "file_type": file_type,
        "file_size_bytes": total_bytes,
        "folder_id": folder_id,
        "page_count": page_count,
        "section_count": section_count,
        "chunk_count": chunk_count,
        "status": doc_status,
        "error_message": error_message,
        "created_at": now_iso,
        "updated_at": now_iso,
    }

    documents = load_documents()
    documents.append(record)
    save_documents(documents)

    return record


@app.get("/api/v1/documents", tags=["Documents"])
def list_documents(
    folder_id: Optional[str] = Query(default=None, description="Filter by folder ID or 'root'"),
    file_type: Optional[str] = Query(default=None, description="Filter by 'pdf' or 'docx'"),
    search: Optional[str] = Query(default=None, description="Search by file name"),
) -> list[dict]:
    """Return all uploaded documents, with optional folder, file_type, and search filters."""
    documents = load_documents()

    if folder_id:
        if folder_id == "root":
            documents = [doc for doc in documents if not doc.get("folder_id")]
        else:
            documents = [doc for doc in documents if doc.get("folder_id") == folder_id]

    if file_type:
        normalized_type = file_type.lower().lstrip(".")
        if normalized_type not in {"pdf", "docx"}:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Invalid file_type filter. Use 'pdf' or 'docx'.",
            )
        documents = [doc for doc in documents if doc["file_type"] == normalized_type]

    if search:
        term = search.lower()
        documents = [doc for doc in documents if term in doc["file_name"].lower()]

    return documents


@app.get("/api/v1/documents/{document_id}", tags=["Documents"])
def get_document(document_id: str) -> dict:
    """Return metadata for a single document."""
    documents = load_documents()
    target = next((doc for doc in documents if doc["id"] == document_id), None)
    if target is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Document not found.",
        )
    return target


@app.get("/api/v1/documents/{document_id}/chunks", tags=["Documents"])
def get_document_chunks(document_id: str) -> list[dict]:
    """Return all indexed chunks stored in ChromaDB for a document."""
    documents = load_documents()
    target = next((doc for doc in documents if doc["id"] == document_id), None)
    if target is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Document not found.",
        )
    return vector_store.get_document_chunks(document_id)


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)
    document_ids: Optional[list[str]] = None
    top_k: int = Field(default=5, ge=1, le=12)


class FolderCreate(BaseModel):
    name: str = Field(..., min_length=1, max_length=120)
    parent_id: Optional[str] = None


@app.get("/api/v1/folders", tags=["Folders"])
def list_folders() -> list[dict]:
    docs = load_documents()
    folders = load_folders()
    result = []
    for f in folders:
        count = sum(1 for d in docs if d.get("folder_id") == f["id"])
        result.append({**f, "document_count": count})
    return result


@app.post("/api/v1/folders", status_code=status.HTTP_201_CREATED, tags=["Folders"])
def create_folder(payload: FolderCreate) -> dict:
    folder = {
        "id": str(uuid4()),
        "name": payload.name.strip(),
        "parent_id": payload.parent_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    folders = load_folders()
    folders.append(folder)
    save_folders(folders)
    return {**folder, "document_count": 0}


@app.delete("/api/v1/folders/{folder_id}", status_code=status.HTTP_204_NO_CONTENT, tags=["Folders"])
def delete_folder(folder_id: str) -> None:
    folders = load_folders()
    if not any(f["id"] == folder_id for f in folders):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Folder not found.")
    save_folders([f for f in folders if f["id"] != folder_id])
    # Unassign documents that lived in the deleted folder instead of losing them
    docs = load_documents()
    for d in docs:
        if d.get("folder_id") == folder_id:
            d["folder_id"] = None
    save_documents(docs)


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


@app.post("/api/v1/agent/chat", tags=["Agent"])
def agent_chat(payload: AgentChatRequest) -> dict:
    """Run the Plan -> Search -> Check -> Retry agent over indexed documents."""
    try:
        return {
            "question": payload.question,
            **run_agent(
                question=payload.question,
                store=vector_store,
                documents=load_documents(),
                document_ids=payload.document_ids,
                max_retries=payload.max_retries,
            ),
        }
    except RuntimeError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=f"Agent failed: {exc}") from exc


@app.post("/api/v1/ai/summarize", tags=["AI Tools"])
def ai_summarize(payload: SummarizeRequest) -> dict:
    docs = load_documents()
    if not any(d["id"] == payload.document_id for d in docs):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Document not found.")
    return summarize_document(payload.document_id, store=vector_store, style=payload.style)


@app.post("/api/v1/ai/extract", tags=["AI Tools"])
def ai_extract(payload: ExtractRequest) -> dict:
    docs = load_documents()
    if not any(d["id"] == payload.document_id for d in docs):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Document not found.")
    return extract_key_info(payload.document_id, store=vector_store, focus=payload.focus)


@app.post("/api/v1/ai/compare", tags=["AI Tools"])
def ai_compare(payload: CompareRequest) -> dict:
    docs = load_documents()
    known_ids = {d["id"] for d in docs}
    missing = [did for did in payload.document_ids if did not in known_ids]
    if missing:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Documents not found: {missing}")
    return compare_documents(payload.document_ids, store=vector_store, focus=payload.focus)


@app.post("/api/v1/chat", tags=["Chat"])
def chat_with_documents(payload: ChatRequest) -> dict:
    """Answer a question strictly from retrieved ChromaDB document chunks."""
    try:
        result = answer_question(
            question=payload.question,
            store=vector_store,
            document_ids=payload.document_ids,
            top_k=payload.top_k,
        )
    except RuntimeError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Chat failed: {exc}",
        ) from exc

    return {
        "question": payload.question,
        **result,
    }


@app.delete(
    "/api/v1/documents/{document_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    tags=["Documents"],
)
def delete_document(document_id: str) -> None:
    """Delete a document's file, ChromaDB vectors, and entry in documents.json."""
    documents = load_documents()
    target = next((doc for doc in documents if doc["id"] == document_id), None)

    if target is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Document not found.",
        )

    vector_store.delete_document_chunks(document_id)
    stored_path = UPLOAD_DIR / target["stored_name"]
    stored_path.unlink(missing_ok=True)

    remaining = [doc for doc in documents if doc["id"] != document_id]
    save_documents(remaining)
