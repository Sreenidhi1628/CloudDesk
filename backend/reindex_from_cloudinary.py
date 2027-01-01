"""Re-index existing CloudDesk documents from Cloudinary into PostgreSQL + pgvector.

Safe & non-destructive:
  - Never deletes any Document row or Cloudinary file.
  - Downloads each document to a temp file, extracts text, chunks it with
    page/section labels, embeds ALL chunks via Gemini (with rate-limit backoff),
    and atomically replaces only that document's document_chunks rows.
  - Marks a document 'ready' ONLY when all chunks are embedded and stored.

Usage (from backend/ folder):
  python reindex_from_cloudinary.py
  python reindex_from_cloudinary.py --only-missing
"""

import argparse
import logging
from pathlib import Path
import sys
import tempfile
import time
import urllib.request

BACKEND_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BACKEND_DIR))

from services.chunker_service import chunk_units
from services.db import Document, DocumentChunk, get_engine, init_db
from services.parser_service import extract_document
from services.vector_service import PgVectorStore
from sqlalchemy.orm import sessionmaker

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("clouddesk.reindex")


def download_file(url: str, dest: Path, timeout: int = 45) -> None:
    req = urllib.request.Request(url, headers={"User-Agent": "CloudDesk-Reindex/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp, dest.open("wb") as out:
        while True:
            buf = resp.read(1024 * 1024)
            if not buf:
                break
            out.write(buf)


def reindex_all(only_missing: bool = False) -> tuple[int, int]:
    init_db()
    engine = get_engine()
    SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    store = PgVectorStore(session_factory=SessionLocal)

    ok_count = 0
    fail_count = 0

    with SessionLocal() as db:
        docs = db.query(Document).order_by(Document.created_at.asc()).all()
        logger.info("Found %d document(s) in database.", len(docs))

        for doc in docs:
            if only_missing:
                embedded = (
                    db.query(DocumentChunk)
                    .filter(
                        DocumentChunk.document_id == doc.id,
                        DocumentChunk.embedding.isnot(None),
                    )
                    .count()
                )
                if doc.status == "ready" and embedded > 0:
                    logger.info("SKIP (already indexed): %s (%d chunks)", doc.file_name, embedded)
                    continue

            if not doc.cloudinary_url:
                doc.status = "failed"
                doc.error_message = "Missing Cloudinary URL; cannot re-index."
                db.commit()
                fail_count += 1
                logger.warning("FAIL (no URL): %s", doc.file_name)
                continue

            ext = f".{doc.file_type.lower().lstrip('.')}"
            tmp_path = Path(tempfile.mktemp(suffix=ext))
            t0 = time.perf_counter()

            try:
                logger.info("Re-indexing: %s ...", doc.file_name)
                doc.status = "processing"
                doc.error_message = None
                db.commit()

                download_file(doc.cloudinary_url, tmp_path)
                units, page_count, section_count = extract_document(tmp_path, doc.file_type)
                if not units:
                    raise ValueError("No readable text found in document.")

                chunks = chunk_units(
                    units=units,
                    document_id=doc.id,
                    file_name=doc.file_name,
                    file_type=doc.file_type,
                )
                saved = store.add_chunks(chunks, user_id=doc.user_id, replace_existing=True)

                doc.page_count = page_count
                doc.section_count = section_count
                doc.chunk_count = saved
                doc.status = "ready"
                doc.error_message = None
                db.commit()

                ok_count += 1
                logger.info(
                    "READY: %s | %d chunks | %.2fs",
                    doc.file_name,
                    saved,
                    time.perf_counter() - t0,
                )
                # Gentle pause between documents to respect Gemini rate limits
                time.sleep(0.5)
            except Exception as exc:
                db.rollback()
                doc.status = "failed"
                doc.error_message = f"Re-indexing failed: {exc}"
                db.commit()
                fail_count += 1
                logger.error("FAILED: %s | %s", doc.file_name, exc)
            finally:
                tmp_path.unlink(missing_ok=True)

    logger.info("Re-index complete: %d ready, %d failed.", ok_count, fail_count)
    return ok_count, fail_count


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Re-index existing CloudDesk documents from Cloudinary into pgvector.")
    parser.add_argument(
        "--only-missing",
        action="store_true",
        help="Skip documents that already have embedded chunks in PostgreSQL.",
    )
    args = parser.parse_args()
    reindex_all(only_missing=args.only_missing)
