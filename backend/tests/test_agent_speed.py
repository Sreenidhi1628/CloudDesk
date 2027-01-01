"""Tests for fast-path 1-search + 1-LLM-call agent, timing logs, retry cap, and timeouts."""

from pathlib import Path
import sys

import pytest

BACKEND_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND_DIR))

from services.agent_service import MAX_SEARCH_RETRIES, run_agent
from services.llm_service import LLMService, LLMTimeoutError


class StubStore:
    def __init__(self, chunks: list[dict]):
        self.chunks = chunks
        self.search_calls = 0

    def _embed_query(self, query: str) -> list[float]:
        return [1.0, 0.0, 0.0]

    def search_chunks_balanced(self, query: str, top_k: int = 8, per_doc_limit: int = 2, document_ids=None, user_id=None, query_vector=None):
        self.search_calls += 1
        return self.chunks[:top_k]

    def search_chunks(self, query: str, top_k: int = 8, document_ids=None, user_id=None, query_vector=None):
        return self.search_chunks_balanced(query, top_k=top_k, document_ids=document_ids, user_id=user_id, query_vector=query_vector)


class CountingFakeLLM:
    def __init__(self, responses: list[dict]):
        self.model = "fake-gemini"
        self.responses = list(responses)
        self.calls = 0

    def generate_json(self, prompt: str, system_instruction: str | None = None) -> dict:
        self.calls += 1
        return self.responses.pop(0) if self.responses else {"found": False, "answer": "", "cited_ids": []}


SAMPLE_CHUNKS = [
    {
        "chroma_id": "d1_0",
        "document_id": "d1",
        "file_name": "syllabus.pdf",
        "file_type": "pdf",
        "chunk_index": 0,
        "page_number": 2,
        "section_title": "",
        "location": "Page 2",
        "text": "The final report deadline is 15 March 2027.",
        "distance": 0.25,
    }
]
SAMPLE_DOCS = [{"id": "d1", "file_name": "syllabus.pdf", "status": "ready"}]


def test_simple_question_uses_one_search_and_one_llm_call():
    store = StubStore(SAMPLE_CHUNKS)
    llm = CountingFakeLLM(
        [
            {
                "found": True,
                "answer": "The final report deadline is 15 March 2027.",
                "cited_ids": ["C1", "C99"],  # C99 must be filtered out
            }
        ]
    )
    res = run_agent(
        question="When is the final report deadline?",
        store=store,
        documents=SAMPLE_DOCS,
        user_id="u1",
        llm=llm,
    )
    assert store.search_calls == 1
    assert llm.calls == 1
    assert res["is_grounded"] is True
    assert res["retries_used"] == 0
    assert len(res["citations"]) == 1
    assert res["citations"][0]["file_name"] == "syllabus.pdf"
    assert res["citations"][0]["location"] == "Page 2"
    # Verify timings are captured
    t = res["timings"]
    assert set(t.keys()) >= {"embed_ms", "search_ms", "llm_calls", "llm_total_ms", "retries_used", "total_ms"}
    assert len(t["llm_calls"]) == 1


def test_retry_cap_is_one_and_refuses_when_still_not_found():
    assert MAX_SEARCH_RETRIES == 1
    store = StubStore(SAMPLE_CHUNKS)
    llm = CountingFakeLLM(
        [
            {"found": False, "answer": "", "cited_ids": []},
            {"sufficient": False, "reason": "try synonym", "refined_query": "submission due date"},
            {"found": False, "answer": "", "cited_ids": []},
        ]
    )
    res = run_agent(
        question="What is the secret password?",
        store=store,
        documents=SAMPLE_DOCS,
        user_id="u1",
        llm=llm,
    )
    assert res["is_grounded"] is False
    assert res["citations"] == []
    assert res["retries_used"] == 1
    assert store.search_calls == 2  # initial + 1 retry max


def test_timeout_raises_clear_user_friendly_error(monkeypatch):
    class TimeoutModels:
        def generate_content(self, **_kwargs):
            raise TimeoutError("504 DEADLINE_EXCEEDED")

    class TimeoutClient:
        models = TimeoutModels()

    service = LLMService(api_key="dummy-key", model="gemini-helium", fallback_model="gemini-3.5-flash-lite")
    monkeypatch.setattr(service, "_get_client", lambda: TimeoutClient())

    with pytest.raises(LLMTimeoutError, match="took too long to respond"):
        service.generate_text("hello")
