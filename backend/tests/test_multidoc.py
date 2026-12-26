"""Multi-document RAG & agent tests (3+ documents)."""

from pathlib import Path
import sys

import pytest

BACKEND_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND_DIR))

from services.agent_service import _rank_relevant_documents, run_agent
from services.rag_service import (
    GROUNDED_SYSTEM_PROMPT,
    NOT_FOUND_MESSAGE,
    answer_question,
)
from services.vector_service import VectorStore


class FakeMultiDocLLM:
    """Fake LLM that records prompts so we can inspect what chunks/docs were passed."""

    def __init__(self, responses: list[dict]):
        self.responses = list(responses)
        self.prompts: list[str] = []

    def generate_json(self, prompt: str, system_instruction: str | None = None) -> dict:
        self.prompts.append(prompt)
        if not self.responses:
            return {"found": False, "answer": NOT_FOUND_MESSAGE, "cited_ids": []}
        return self.responses.pop(0)


@pytest.fixture
def three_doc_store(tmp_path: Path):
    """Create 3 documents: one LARGE doc (8 chunks) + two smaller docs."""
    store = VectorStore(persist_dir=tmp_path / "chroma", collection_name="test_multidoc")

    chunks = []
    # Large document (8 chunks about refund policy — would crowd out others without balancing)
    for i in range(8):
        chunks.append(
            {
                "chroma_id": f"big_{i}",
                "document_id": "big",
                "file_name": "big_handbook.pdf",
                "file_type": "pdf",
                "chunk_index": i,
                "page_number": i + 1,
                "section_title": "",
                "location": f"Page {i + 1}",
                "text": f"Handbook policy section {i + 1}: refund deadline policy allows refunds within 14 days.",
            }
        )

    # Small doc 2: disagrees on refund deadline
    chunks.append(
        {
            "chroma_id": "contract_0",
            "document_id": "contract",
            "file_name": "vendor_contract.docx",
            "file_type": "docx",
            "chunk_index": 0,
            "page_number": None,
            "section_title": "Refund Policy",
            "location": "Section: Refund Policy",
            "text": "Vendor refund deadline policy allows full refunds within 30 days of purchase.",
        }
    )

    # Small doc 3: completely different topic (travel expenses)
    chunks.append(
        {
            "chroma_id": "travel_0",
            "document_id": "travel",
            "file_name": "travel_guide.pdf",
            "file_type": "pdf",
            "chunk_index": 0,
            "page_number": 3,
            "section_title": "",
            "location": "Page 3",
            "text": "Reimbursement for train tickets and hotel meals requires original receipts.",
        }
    )

    # Also add a chunk mentioning refund timeline notes in doc 4? No, keep doc 3 relevant for combined test:
    chunks.append(
        {
            "chroma_id": "faq_0",
            "document_id": "faq",
            "file_name": "customer_faq.pdf",
            "file_type": "pdf",
            "chunk_index": 0,
            "page_number": 2,
            "section_title": "",
            "location": "Page 2",
            "text": "To request a refund deadline exception, email support@example.com with your order ID.",
        }
    )

    store.add_chunks(chunks, user_id="user-1")
    docs = [
        {"id": "big", "file_name": "big_handbook.pdf", "status": "ready"},
        {"id": "contract", "file_name": "vendor_contract.docx", "status": "ready"},
        {"id": "travel", "file_name": "travel_guide.pdf", "status": "ready"},
        {"id": "faq", "file_name": "customer_faq.pdf", "status": "ready"},
    ]
    return store, docs


def test_balanced_retrieval_prevents_large_doc_crowding_out(three_doc_store):
    store, _ = three_doc_store
    results = store.search_chunks_balanced(
        query="refund deadline policy",
        top_k=6,
        per_doc_limit=2,
        user_id="user-1",
    )
    doc_ids = {r["document_id"] for r in results}
    # Even though big_handbook.pdf has 8 matching chunks, contract and faq MUST also appear
    assert "big" in doc_ids
    assert "contract" in doc_ids
    assert "faq" in doc_ids
    # The top 4 balanced slots must include at most 2 chunks from the large document
    first_pass = results[:4]
    assert sum(1 for r in first_pass if r["document_id"] == "big") <= 2


def test_answer_combines_multiple_docs_and_shows_disagreement(three_doc_store):
    store, _ = three_doc_store
    fake = FakeMultiDocLLM(
        [
            {
                "found": True,
                "answer": (
                    "The documents disagree on the refund deadline: "
                    "big_handbook.pdf says 14 days, while vendor_contract.docx says 30 days. "
                    "For exceptions, customer_faq.pdf says to email support@example.com."
                ),
                "cited_ids": ["C1", "C2", "C3"],
            }
        ]
    )
    res = answer_question(
        question="What is the refund deadline policy and how do I request an exception?",
        store=store,
        llm=fake,
        user_id="user-1",
        top_k=6,
        per_doc_limit=1,
    )
    assert res["is_grounded"] is True
    assert "14 days" in res["content"] and "30 days" in res["content"]
    cited_files = {c["file_name"] for c in res["citations"]}
    assert cited_files == {"big_handbook.pdf", "vendor_contract.docx", "customer_faq.pdf"}
    assert "NEVER ask the user to choose" in GROUNDED_SYSTEM_PROMPT


def test_compare_without_naming_files_picks_relevant_docs(three_doc_store):
    store, docs = three_doc_store
    ranked = _rank_relevant_documents(
        query="compare refund deadline policy",
        store=store,
        available_docs=docs,
        user_id="user-1",
        max_docs=5,
    )
    ranked_names = [d["file_name"] for d in ranked]
    assert "big_handbook.pdf" in ranked_names
    assert "vendor_contract.docx" in ranked_names
    # Unrelated travel_guide.pdf should not be dragged into a refund comparison
    assert "travel_guide.pdf" not in ranked_names


def test_agent_auto_searches_all_docs_and_refuses_when_absent(three_doc_store):
    store, docs = three_doc_store
    fake = FakeMultiDocLLM(
        [
            {"tool": "search_documents", "search_query": "quantum teleportation recipe", "reason": "search all"},
            {"sufficient": False, "reason": "none", "refined_query": ""},
        ]
    )
    res = run_agent(
        question="What is the quantum teleportation recipe?",
        store=store,
        documents=docs,
        document_ids=None,  # No checkboxes selected
        user_id="user-1",
        llm=fake,
        max_retries=1,
    )
    assert res["is_grounded"] is False
    assert res["content"] == NOT_FOUND_MESSAGE
    assert res["citations"] == []


def test_optional_document_ids_narrows_search(three_doc_store):
    store, _ = three_doc_store
    results = store.search_chunks_balanced(
        query="refund deadline policy",
        top_k=5,
        per_doc_limit=2,
        document_ids=["contract"],
        user_id="user-1",
    )
    assert len(results) >= 1
    assert all(r["document_id"] == "contract" for r in results)
