"""Grounded RAG Q&A service.

Answers come ONLY from retrieved ChromaDB chunks, show exact source file name
and page/section, and clearly refuse when the answer is not present.
"""

from typing import Optional

from services.llm_service import LLMService, llm_service
from services.vector_service import PgVectorStore as VectorStore

NOT_FOUND_MESSAGE = "I could not find this information in your uploaded documents."
# Calibrated cosine distance threshold for Gemini gemini-embedding-001 (768-dim)
# Relevant matches are typically 0.15-0.40; unrelated questions are typically > 0.50
MAX_COSINE_DISTANCE = 0.45

GROUNDED_SYSTEM_PROMPT = """You are CloudDesk, a strict document question-answering assistant.

RULES (MUST FOLLOW):
1. Answer ONLY using facts explicitly stated in the provided SOURCES below.
2. Do NOT use outside knowledge, assumptions, or general facts not in SOURCES.
3. NEVER ask the user to choose, select, or specify a particular document. Always answer directly by searching and combining information across ALL provided SOURCES.
4. If the answer spans multiple documents, combine the relevant facts into one clear answer and include every file's source tag in "cited_ids".
5. If documents disagree or give conflicting values, explicitly state what EACH document says (naming each file) and cite every conflicting source tag in "cited_ids".
6. If the SOURCES do not clearly answer the user's question, set "found": false, "answer": "I could not find this information in your uploaded documents.", and "cited_ids": [].
7. When "found": true, list every source tag you relied on in "cited_ids" (for example ["C1", "C2"]).
8. Return ONLY a valid JSON object matching this exact schema:
{
  "found": true,
  "answer": "Concise grounded answer here.",
  "cited_ids": ["C1"]
}"""


def format_sources(chunks: list[dict]) -> tuple[str, dict[str, dict]]:
    """Format retrieved chunks with explicit citation tags like [C1 | file.pdf | Page 2]."""
    lines: list[str] = []
    tag_map: dict[str, dict] = {}
    for idx, chunk in enumerate(chunks, start=1):
        tag = f"C{idx}"
        tag_map[tag] = chunk
        lines.append(
            f"[{tag} | {chunk['file_name']} | {chunk['location']}]\n{chunk['text']}"
        )
    return "\n\n---\n\n".join(lines), tag_map


def build_citations(cited_ids: list[str], tag_map: dict[str, dict]) -> list[dict]:
    """Verify cited IDs against retrieved chunks so fake citations cannot appear."""
    citations: list[dict] = []
    seen: set[str] = set()
    for raw_id in cited_ids:
        tag = str(raw_id).strip().strip("[]")
        if tag in tag_map and tag not in seen:
            seen.add(tag)
            chunk = tag_map[tag]
            citations.append(
                {
                    "document_id": chunk["document_id"],
                    "file_name": chunk["file_name"],
                    "location": chunk["location"],
                    "snippet": chunk["text"][:260].strip(),
                }
            )
    return citations


def answer_question(
    question: str,
    store: VectorStore,
    llm: Optional[LLMService] = None,
    document_ids: Optional[list[str]] = None,
    user_id: Optional[str] = None,
    top_k: int = 8,
    per_doc_limit: int = 2,
    max_distance: float = MAX_COSINE_DISTANCE,
) -> dict:
    """Retrieve balanced chunks across documents, ask Gemini strictly, and verify citations."""
    llm_client = llm or llm_service
    matches = store.search_chunks_balanced(
        query=question,
        top_k=top_k,
        per_doc_limit=per_doc_limit,
        document_ids=document_ids,
        user_id=user_id,
    )
    relevant = [m for m in matches if m["distance"] <= max_distance]

    if not relevant:
        return {
            "content": NOT_FOUND_MESSAGE,
            "is_grounded": False,
            "citations": [],
            "retrieved_count": 0,
        }

    context_text, tag_map = format_sources(relevant)
    prompt = f"SOURCES:\n{context_text}\n\nUSER QUESTION: {question}"

    result = llm_client.generate_json(prompt, system_instruction=GROUNDED_SYSTEM_PROMPT)
    found = bool(result.get("found", False))
    answer = str(result.get("answer") or "").strip()
    cited_ids = result.get("cited_ids") or []

    verified_citations = build_citations(cited_ids, tag_map) if isinstance(cited_ids, list) else []

    if not found or not answer or not verified_citations:
        return {
            "content": NOT_FOUND_MESSAGE,
            "is_grounded": False,
            "citations": [],
            "retrieved_count": len(relevant),
        }

    return {
        "content": answer,
        "is_grounded": True,
        "citations": verified_citations,
        "retrieved_count": len(relevant),
    }
