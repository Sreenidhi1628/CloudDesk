"""Phase 5 tests: agentic Plan -> Search -> Check -> Retry loop + tools."""

from pathlib import Path
import sys

import pytest

BACKEND_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND_DIR))

from services.agent_service import (
    MAX_SEARCH_RETRIES,
    compare_documents,
    extract_key_info,
    run_agent,
    summarize_document,
)
from services.vector_service import VectorStore


class FakeLLM:
    """Deterministic fake LLM for testing agent retry limits and tool routing."""

    def __init__(self, responses: list[dict]):
        self.responses = list(responses)
        self.calls = 0

    def generate_json(self, prompt: str, system_instruction: str | None = None) -> dict:
        self.calls += 1
        if not self.responses:
            return {"found": False, "answer": "", "cited_ids": []}
        return self.responses.pop(0)


@pytest.fixture
def seeded_store(tmp_path: Path):
    store = VectorStore(persist_dir=tmp_path / "chroma", collection_name="test_agent")
    store.add_chunks(
        [
            {
                "chroma_id": "d1_0",
                "document_id": "d1",
                "file_name": "vendor_a.pdf",
                "file_type": "pdf",
                "chunk_index": 0,
                "page_number": 1,
                "section_title": "",
                "location": "Page 1",
                "text": "Vendor A monthly fee is $1000. Cancellation requires 14 days written notice.",
            },
            {
                "chroma_id": "d2_0",
                "document_id": "d2",
                "file_name": "vendor_b.docx",
                "file_type": "docx",
                "chunk_index": 0,
                "page_number": None,
                "section_title": "Termination",
                "location": "Section: Termination",
                "text": "Vendor B monthly fee is $1200. Termination requires 30 days written notice.",
            },
        ]
    )
    docs = [
        {"id": "d1", "file_name": "vendor_a.pdf", "status": "ready"},
        {"id": "d2", "file_name": "vendor_b.docx", "status": "ready"},
    ]
    return store, docs


def test_agent_retries_are_capped_at_max_retries(seeded_store):
    store, docs = seeded_store
    # Plan -> check1 (insufficient, retry 1) -> check2 (insufficient, retry 2) -> check3 (stop) -> final answer
    fake = FakeLLM(
        [
            {"tool": "search_documents", "search_query": "fee", "reason": "user asked about fee"},
            {"sufficient": False, "reason": "need more detail", "refined_query": "monthly fee"},
            {"sufficient": False, "reason": "still unsure", "refined_query": "pricing notice"},
            {"sufficient": False, "reason": "giving up", "refined_query": "anything else"},
            {"found": True, "answer": "Vendor A charges $1000.", "cited_ids": ["C1"]},
        ]
    )
    res = run_agent("What does Vendor A charge?", store=store, documents=docs, llm=fake, max_retries=MAX_SEARCH_RETRIES)
    assert res["tool_used"] == "search_documents"
    assert res["retries_used"] == MAX_SEARCH_RETRIES
    assert res["is_grounded"] is True
    assert res["citations"][0]["file_name"] == "vendor_a.pdf"


def test_summarize_document_returns_verified_citations(seeded_store):
    store, _ = seeded_store
    fake = FakeLLM(
        [
            {
                "summary": "Vendor A charges $1000 monthly with 14 days cancellation notice.",
                "key_points": ["$1000 monthly fee", "14 days notice"],
                "cited_ids": ["C1", "INVALID_TAG"],
            }
        ]
    )
    res = summarize_document("d1", store=store, style="brief", llm=fake)
    assert res["is_grounded"] is True
    assert len(res["key_points"]) == 2
    assert len(res["citations"]) == 1
    assert res["citations"][0]["location"] == "Page 1"


def test_extract_key_info_verifies_source_tags(seeded_store):
    store, _ = seeded_store
    fake = FakeLLM(
        [
            {
                "items": [
                    {"category": "Amount", "value": "$1200/month", "cited_id": "C1"},
                    {"category": "Fake", "value": "should be dropped", "cited_id": "C99"},
                ]
            }
        ]
    )
    res = extract_key_info("d2", store=store, focus="amounts", llm=fake)
    assert res["is_grounded"] is True
    assert len(res["items"]) == 1
    assert res["items"][0]["location"] == "Section: Termination"


def test_compare_documents_returns_differences_with_citations(seeded_store):
    store, _ = seeded_store
    fake = FakeLLM(
        [
            {
                "summary": "Vendor A is cheaper and requires shorter notice.",
                "similarities": ["Both charge monthly fees."],
                "differences": [
                    {
                        "aspect": "Cancellation Notice",
                        "details": [
                            {"file_name": "vendor_a.pdf", "value": "14 days", "cited_id": "C1"},
                            {"file_name": "vendor_b.docx", "value": "30 days", "cited_id": "C2"},
                        ],
                    }
                ],
                "cited_ids": ["C1", "C2"],
            }
        ]
    )
    res = compare_documents(["d1", "d2"], store=store, focus="cancellation notice", llm=fake)
    assert res["is_grounded"] is True
    assert len(res["differences"]) == 1
    assert len(res["citations"]) == 2
    assert {c["file_name"] for c in res["citations"]} == {"vendor_a.pdf", "vendor_b.docx"}
