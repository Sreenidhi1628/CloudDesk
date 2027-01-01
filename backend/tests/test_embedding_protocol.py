"""Tests for LocalTextEmbeddingFunction compatibility with ChromaDB 1.5.9."""

from pathlib import Path
import sys

BACKEND_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND_DIR))

from services.vector_service import LocalTextEmbeddingFunction, VectorStore


def test_local_embedding_implements_chromadb_159_protocol():
    ef = LocalTextEmbeddingFunction()
    for method in (
        "__call__",
        "embed_query",
        "embed_with_retries",
        "name",
        "get_config",
        "build_from_config",
        "default_space",
        "supported_spaces",
        "validate_config",
        "validate_config_update",
        "is_legacy",
    ):
        assert callable(getattr(ef, method, None)), f"Missing {method}"

    assert ef.is_legacy() is False
    assert ef.name() == "clouddesk_local_hash"
    assert ef.default_space() == "cosine"

    # Documents and queries must use the exact same embedding method
    sample = ["CloudDesk refund policy deadline is 30 days."]
    assert ef.embed_query(sample) == ef(sample)

    # Config round-trip
    rebuilt = LocalTextEmbeddingFunction.build_from_config(ef.get_config())
    assert rebuilt.embed_query(sample) == ef.embed_query(sample)


def test_real_chromadb_query_without_mocking_embedding(tmp_path: Path):
    """Runs an actual add_chunks + query + balanced query through ChromaDB."""
    store = VectorStore(
        persist_dir=tmp_path / "chroma_real_ef",
        collection_name="test_real_ef",
    )
    store.add_chunks(
        [
            {
                "chroma_id": "doc1_0",
                "document_id": "doc1",
                "file_name": "handbook.pdf",
                "file_type": "pdf",
                "chunk_index": 0,
                "page_number": 4,
                "section_title": "",
                "location": "Page 4",
                "text": "The final report submission deadline is 15 March 2027.",
            },
            {
                "chroma_id": "doc2_0",
                "document_id": "doc2",
                "file_name": "travel.pdf",
                "file_type": "pdf",
                "chunk_index": 0,
                "page_number": 1,
                "section_title": "",
                "location": "Page 1",
                "text": "Hotel meal reimbursements require original receipts.",
            },
        ],
        user_id="user-1",
    )

    matches = store.search_chunks(
        query="When is the report submission deadline?",
        top_k=2,
        user_id="user-1",
    )
    assert len(matches) == 2
    assert matches[0]["document_id"] == "doc1"
    assert matches[0]["location"] == "Page 4"

    balanced = store.search_chunks_balanced(
        query="report submission deadline",
        top_k=2,
        per_doc_limit=1,
        user_id="user-1",
    )
    assert len(balanced) == 2
    assert balanced[0]["document_id"] == "doc1"
