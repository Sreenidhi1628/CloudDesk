"""CloudDesk Backend — Phase 2: FastAPI Setup & Document Upload.

This module provides simple endpoints to upload, list, and delete PDF and DOCX
documents. Files are stored locally in backend/uploads/ with unique names, and
their metadata is stored in backend/documents.json.

Text extraction, ChromaDB indexing, authentication, and AI features will be
added in later phases.
"""

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Optional
from uuid import uuid4

from fastapi import FastAPI, File, HTTPException, Query, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
UPLOAD_DIR = BASE_DIR / "uploads"
METADATA_FILE = BASE_DIR / "documents.json"

ALLOWED_EXTENSIONS = {".pdf", ".docx"}
MAX_FILE_SIZE_MB = 10
MAX_FILE_SIZE_BYTES = MAX_FILE_SIZE_MB * 1024 * 1024  # 10 MB
CHUNK_SIZE_BYTES = 1024 * 1024  # Read uploads in 1 MB chunks

# Make sure storage locations exist when the app starts
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
if not METADATA_FILE.exists():
    METADATA_FILE.write_text("[]", encoding="utf-8")

# ---------------------------------------------------------------------------
# FastAPI App
# ---------------------------------------------------------------------------
app = FastAPI(
    title="CloudDesk API",
    version="0.1.0",
    description="Phase 2 backend for uploading, listing, and deleting PDF and DOCX documents.",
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


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------
@app.get("/api/v1/health", tags=["Health"])
def health_check() -> dict:
    """Simple check to confirm the API is running."""
    return {
        "status": "ok",
        "phase": 2,
        "upload_dir": str(UPLOAD_DIR.name),
        "document_count": len(load_documents()),
    }


@app.post(
    "/api/v1/documents/upload",
    status_code=status.HTTP_201_CREATED,
    tags=["Documents"],
)
async def upload_document(file: UploadFile = File(...)) -> dict:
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
    record = {
        "id": document_id,
        "file_name": original_name,
        "stored_name": stored_name,
        "file_type": extension.lstrip("."),
        "file_size_bytes": total_bytes,
        "status": "pending",
        "created_at": now_iso,
        "updated_at": now_iso,
    }

    documents = load_documents()
    documents.append(record)
    save_documents(documents)

    return record


@app.get("/api/v1/documents", tags=["Documents"])
def list_documents(
    file_type: Optional[str] = Query(default=None, description="Filter by 'pdf' or 'docx'"),
    search: Optional[str] = Query(default=None, description="Search by file name"),
) -> list[dict]:
    """Return all uploaded documents, with optional file_type and search filters."""
    documents = load_documents()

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


@app.delete(
    "/api/v1/documents/{document_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    tags=["Documents"],
)
def delete_document(document_id: str) -> None:
    """Delete a document's file from uploads/ and remove its entry from documents.json."""
    documents = load_documents()
    target = next((doc for doc in documents if doc["id"] == document_id), None)

    if target is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Document not found.",
        )

    stored_path = UPLOAD_DIR / target["stored_name"]
    stored_path.unlink(missing_ok=True)

    remaining = [doc for doc in documents if doc["id"] != document_id]
    save_documents(remaining)
