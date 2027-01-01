"""Shared test helpers for PgVectorStore tests (runs with zero ChromaDB dependency)."""

import hashlib
import math
from pathlib import Path
import re
import sys

from sqlalchemy.orm import sessionmaker

BACKEND_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND_DIR))

from services import db as db_mod
from services.vector_service import PgVectorStore

_WORD_RE = re.compile(r"[a-z0-9]+")
_STOP = {"a", "an", "and", "are", "as", "at", "be", "by", "do", "for", "from", "in", "is", "it", "of", "on", "or", "the", "this", "to", "what", "when", "where", "which", "who", "with"}


def fake_embed_one(text: str, dim: int = 64) -> list[float]:
    """Deterministic local embedder for fast offline unit tests."""
    vec = [0.0] * dim
    tokens = [t for t in _WORD_RE.findall(text.lower()) if t not in _STOP] or _WORD_RE.findall(text.lower())
    for tok in tokens:
        digest = hashlib.blake2b(tok.encode("utf-8"), digest_size=8).digest()
        idx = int.from_bytes(digest[:4], "little") % dim
        sign = 1.0 if (digest[4] & 1) == 0 else -1.0
        vec[idx] += sign * 1.0
    norm = math.sqrt(sum(v * v for v in vec))
    return [v / norm for v in vec] if norm > 0 else vec


def make_test_db_and_store(tmp_path: Path, db_name: str = "test.db"):
    engine = db_mod.build_engine(f"sqlite:///{tmp_path / db_name}")
    SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    db_mod.Base.metadata.create_all(bind=engine)
    store = PgVectorStore(
        session_factory=SessionLocal,
        embed_documents_fn=lambda texts: [fake_embed_one(t) for t in texts],
        embed_query_fn=lambda q: fake_embed_one(q),
    )
    return SessionLocal, store
