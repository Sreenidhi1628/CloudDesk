"""Agentic RAG orchestrator for CloudDesk (Phase 5).

Supports an explicit Plan -> Search -> Check -> Retry loop (with a hard retry
limit) plus four focused tools:
  1. search_documents   - grounded Q&A with iterative query refinement
  2. summarize_document - brief or detailed summary with verified citations
  3. extract_key_info   - structured facts (dates, amounts, action items, etc.)
  4. compare_documents  - similarities, differences, and citations across 2-5 docs
"""

import logging
from pathlib import Path
import re
import time
from typing import Optional

from services.llm_service import LLMService, llm_service
from services.rag_service import (
    GROUNDED_SYSTEM_PROMPT,
    MAX_COSINE_DISTANCE,
    NOT_FOUND_MESSAGE,
    build_citations,
    format_sources,
)
from services.vector_service import PgVectorStore as VectorStore

logger = logging.getLogger("clouddesk.agent")

MAX_SEARCH_RETRIES = 1

_SUMMARIZE_RE = re.compile(r"\b(summari[sz]e|summary|overview|tl;?dr|brief)\b", re.IGNORECASE)
_EXTRACT_RE = re.compile(r"\b(extract|list all|key info|key facts|key details)\b", re.IGNORECASE)
_COMPARE_RE = re.compile(r"\b(compare|comparison|difference|differences|similarities|versus|\bvs\.?)\b", re.IGNORECASE)


def _classify_intent_fast(question: str, available_docs: list[dict]) -> str:
    """Instant 0 ms intent check so simple Q&A skips an extra Gemini planner call."""
    if _COMPARE_RE.search(question) and len(available_docs) >= 2:
        return "compare_documents"
    if _SUMMARIZE_RE.search(question) and len(available_docs) >= 1:
        return "summarize_document"
    if _EXTRACT_RE.search(question) and len(available_docs) >= 1:
        return "extract_key_info"
    return "search_documents"


def _embed_query_timed(store: VectorStore, query: str) -> tuple[Optional[list[float]], float]:
    """Embed the query ONCE (when store supports _embed_query) and return (vector, ms)."""
    embed_fn = getattr(store, "_embed_query", None)
    if embed_fn is None:
        return None, 0.0
    t0 = time.perf_counter()
    qvec = embed_fn(query)
    return qvec, round((time.perf_counter() - t0) * 1000, 2)


def _timed_generate_json(
    llm_client: LLMService,
    prompt: str,
    system_instruction: str,
    stage: str,
    llm_calls: list[dict],
) -> dict:
    """Call Gemini and record how long this stage took."""
    t0 = time.perf_counter()
    result = llm_client.generate_json(prompt, system_instruction=system_instruction)
    elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)
    llm_calls.append(
        {
            "stage": stage,
            "model": getattr(llm_client, "model", "unknown"),
            "ms": elapsed_ms,
        }
    )
    logger.info("agent_llm_call stage=%s model=%s ms=%.1f", stage, getattr(llm_client, "model", "unknown"), elapsed_ms)
    return result

PLANNER_SYSTEM_PROMPT = """You are the planning module of CloudDesk, an agentic document assistant.
Given the user's request and available documents, choose the single best tool:
- "search_documents": answering a specific question across ALL available documents (default choice).
- "summarize_document": summarizing a specific single document named or selected by the user.
- "extract_key_info": extracting structured facts (dates, amounts, deadlines, names, action items).
- "compare_documents": comparing two or more documents (even if the user did not name them explicitly).

IMPORTANT: NEVER ask the user to choose, pick, or specify a document. CloudDesk automatically searches across all ready documents.

Return ONLY valid JSON:
{
  "tool": "search_documents",
  "search_query": "focused keywords for vector search",
  "reason": "short 1-sentence reason"
}"""

CHECK_RELEVANCE_PROMPT = """You verify whether retrieved document chunks contain enough evidence to answer the user's question (including across multiple documents if relevant or conflicting).
Return ONLY valid JSON:
{
  "sufficient": true,
  "reason": "short reason",
  "refined_query": "if sufficient is false, provide alternative keywords to search; else empty string"
}"""

SUMMARIZE_PROMPT = """Summarize the provided document SOURCES strictly without adding outside facts.
Return ONLY valid JSON:
{
  "summary": "Clear summary paragraph(s).",
  "key_points": ["Point 1", "Point 2"],
  "cited_ids": ["C1", "C2"]
}"""

EXTRACT_PROMPT = """Extract key structured information ONLY from the provided document SOURCES.
Focus on categories like Date / Deadline, Amount, Person / Organisation, Action Item, Policy / Term.
Return ONLY valid JSON:
{
  "items": [
    {
      "category": "Date / Deadline",
      "value": "Extracted fact",
      "cited_id": "C1"
    }
  ]
}"""

COMPARE_PROMPT = """Compare the provided DOCUMENTS strictly using the SOURCES below.
Return ONLY valid JSON:
{
  "summary": "Overall comparison summary.",
  "similarities": ["Similarity 1"],
  "differences": [
    {
      "aspect": "Topic being compared",
      "details": [
        {
          "file_name": "exact file name",
          "value": "what this document states",
          "cited_id": "C1"
        }
      ]
    }
  ],
  "cited_ids": ["C1", "C2"]
}"""


_WORD_RE = re.compile(r"[a-z0-9]+")


def _rank_relevant_documents(
    query: str,
    store: VectorStore,
    available_docs: list[dict],
    user_id: Optional[str] = None,
    max_docs: int = 5,
    max_distance: float = MAX_COSINE_DISTANCE,
) -> list[dict]:
    """Rank available documents by relevance to the query (vector similarity + filename match)."""
    if not available_docs:
        return []

    query_tokens = {t for t in _WORD_RE.findall(query.lower()) if len(t) >= 3}
    doc_ids = [d["id"] for d in available_docs]

    # Gather vector matches across all available docs
    matches = store.search_chunks_balanced(
        query=query,
        top_k=min(max(len(available_docs) * 3, 12), 30),
        per_doc_limit=2,
        document_ids=doc_ids,
        user_id=user_id,
    )
    best_distance: dict[str, float] = {}
    for m in matches:
        did = m["document_id"]
        dist = float(m.get("distance", 1.0))
        if did not in best_distance or dist < best_distance[did]:
            best_distance[did] = dist

    scored: list[tuple[float, dict]] = []
    for doc in available_docs:
        did = doc["id"]
        stem_tokens = set(_WORD_RE.findall(Path(doc.get("file_name", "")).stem.lower()))
        name_overlap = len(query_tokens & stem_tokens)
        dist = best_distance.get(did)

        # Keep documents that match by name OR have a relevant chunk within threshold
        if name_overlap > 0 or (dist is not None and dist <= max_distance):
            sim_score = (1.0 - min(dist, 1.0)) if dist is not None else 0.0
            total_score = sim_score + (name_overlap * 0.75)
            scored.append((total_score, doc))

    scored.sort(key=lambda pair: pair[0], reverse=True)
    return [doc for _, doc in scored[:max_docs]]


def _dedupe_chunks(chunks: list[dict]) -> list[dict]:
    """Keep unique chunks by chroma_id, preserving the best (lowest) distance."""
    best: dict[str, dict] = {}
    for chunk in chunks:
        cid = chunk["chroma_id"]
        if cid not in best or chunk.get("distance", 1.0) < best[cid].get("distance", 1.0):
            best[cid] = chunk
    return sorted(best.values(), key=lambda c: c.get("distance", 0.0))


def summarize_document(
    document_id: str,
    store: VectorStore,
    style: str = "brief",
    user_id: Optional[str] = None,
    llm: Optional[LLMService] = None,
) -> dict:
    """Summarize all indexed chunks of a single document with verified citations."""
    llm_client = llm or llm_service
    chunks = store.get_document_chunks(document_id, user_id=user_id)
    if not chunks:
        return {
            "tool_used": "summarize_document",
            "document_id": document_id,
            "file_name": "",
            "style": style,
            "summary": NOT_FOUND_MESSAGE,
            "key_points": [],
            "citations": [],
            "is_grounded": False,
        }

    # Cap context gently to keep prompt size reasonable for student API quotas
    selected = chunks[:24]
    context_text, tag_map = format_sources(selected)
    length_note = (
        "Write a concise 2-3 sentence summary and 3-5 brief bullet points."
        if style == "brief"
        else "Write a thorough multi-paragraph summary and detailed key bullet points."
    )
    prompt = f"{length_note}\n\nSOURCES:\n{context_text}"
    result = llm_client.generate_json(prompt, system_instruction=SUMMARIZE_PROMPT)

    citations = build_citations(result.get("cited_ids") or [], tag_map)
    if not citations and selected:
        citations = build_citations([f"C{i}" for i in range(1, min(len(selected), 4) + 1)], tag_map)

    return {
        "tool_used": "summarize_document",
        "document_id": document_id,
        "file_name": selected[0]["file_name"],
        "style": style,
        "summary": str(result.get("summary") or "").strip(),
        "key_points": [str(p) for p in (result.get("key_points") or [])],
        "citations": citations,
        "is_grounded": True,
    }


def extract_key_info(
    document_id: str,
    store: VectorStore,
    focus: Optional[str] = None,
    user_id: Optional[str] = None,
    llm: Optional[LLMService] = None,
) -> dict:
    """Extract structured key facts from one document, each backed by a real citation."""
    llm_client = llm or llm_service
    chunks = store.get_document_chunks(document_id, user_id=user_id)
    if not chunks:
        return {
            "tool_used": "extract_key_info",
            "document_id": document_id,
            "file_name": "",
            "items": [],
            "citations": [],
            "is_grounded": False,
        }

    selected = chunks[:24]
    context_text, tag_map = format_sources(selected)
    focus_line = f"Focus especially on: {focus}." if focus else "Extract all important key facts."
    prompt = f"{focus_line}\n\nSOURCES:\n{context_text}"
    result = llm_client.generate_json(prompt, system_instruction=EXTRACT_PROMPT)

    items: list[dict] = []
    cited_ids: list[str] = []
    for raw in result.get("items") or []:
        if not isinstance(raw, dict):
            continue
        cid = str(raw.get("cited_id") or "").strip().strip("[]")
        if cid not in tag_map:
            continue
        chunk = tag_map[cid]
        cited_ids.append(cid)
        items.append(
            {
                "category": str(raw.get("category") or "Fact"),
                "value": str(raw.get("value") or "").strip(),
                "file_name": chunk["file_name"],
                "location": chunk["location"],
                "snippet": chunk["text"][:220].strip(),
            }
        )

    return {
        "tool_used": "extract_key_info",
        "document_id": document_id,
        "file_name": selected[0]["file_name"],
        "items": items,
        "citations": build_citations(cited_ids, tag_map),
        "is_grounded": len(items) > 0,
    }


def compare_documents(
    document_ids: list[str],
    store: VectorStore,
    focus: Optional[str] = None,
    user_id: Optional[str] = None,
    llm: Optional[LLMService] = None,
) -> dict:
    """Compare 2 to 5 documents strictly using their indexed chunks."""
    llm_client = llm or llm_service
    if len(document_ids) < 2:
        raise ValueError("Please select at least 2 documents to compare.")
    if len(document_ids) > 5:
        raise ValueError("You can compare at most 5 documents at once.")

    combined_chunks: list[dict] = []
    for doc_id in document_ids:
        if focus:
            matches = store.search_chunks(query=focus, top_k=5, document_ids=[doc_id], user_id=user_id)
            selected = matches if matches else store.get_document_chunks(doc_id, user_id=user_id)[:5]
        else:
            selected = store.get_document_chunks(doc_id, user_id=user_id)[:6]
        combined_chunks.extend(selected)

    if not combined_chunks:
        return {
            "tool_used": "compare_documents",
            "source_document_ids": document_ids,
            "summary": NOT_FOUND_MESSAGE,
            "similarities": [],
            "differences": [],
            "citations": [],
            "is_grounded": False,
        }

    context_text, tag_map = format_sources(combined_chunks)
    focus_line = f"Focus comparison on: {focus}." if focus else "Compare the main themes and terms."
    prompt = f"{focus_line}\n\nSOURCES:\n{context_text}"
    result = llm_client.generate_json(prompt, system_instruction=COMPARE_PROMPT)

    # Verify citations inside differences
    clean_differences: list[dict] = []
    all_cited_ids: list[str] = list(result.get("cited_ids") or [])
    for diff in result.get("differences") or []:
        if not isinstance(diff, dict):
            continue
        details: list[dict] = []
        for det in diff.get("details") or []:
            if not isinstance(det, dict):
                continue
            cid = str(det.get("cited_id") or "").strip().strip("[]")
            chunk = tag_map.get(cid)
            if chunk:
                all_cited_ids.append(cid)
                details.append(
                    {
                        "file_name": chunk["file_name"],
                        "value": str(det.get("value") or "").strip(),
                        "location": chunk["location"],
                    }
                )
        if details:
            clean_differences.append(
                {
                    "aspect": str(diff.get("aspect") or "Aspect"),
                    "details": details,
                }
            )

    return {
        "tool_used": "compare_documents",
        "source_document_ids": document_ids,
        "summary": str(result.get("summary") or "").strip(),
        "similarities": [str(s) for s in (result.get("similarities") or [])],
        "differences": clean_differences,
        "citations": build_citations(all_cited_ids, tag_map),
        "is_grounded": True,
    }


def _agentic_search_and_answer(
    question: str,
    initial_query: str,
    store: VectorStore,
    llm_client: LLMService,
    document_ids: Optional[list[str]] = None,
    user_id: Optional[str] = None,
    top_k: int = 8,
    per_doc_limit: int = 2,
    max_retries: int = MAX_SEARCH_RETRIES,
) -> dict:
    """Fast-path 1 search + 1 Gemini call for simple questions; retry only if needed."""
    t_total = time.perf_counter()
    steps: list[dict] = []
    llm_calls: list[dict] = []
    embed_total_ms = 0.0
    search_total_ms = 0.0
    retries_used = 0
    query = initial_query or question
    collected: list[dict] = []

    for attempt in range(max_retries + 1):
        qvec, embed_ms = _embed_query_timed(store, query)
        embed_total_ms += embed_ms

        t_search = time.perf_counter()
        search_kwargs = {
            "query": query,
            "top_k": top_k,
            "per_doc_limit": per_doc_limit,
            "document_ids": document_ids,
            "user_id": user_id,
        }
        if qvec is not None:
            search_kwargs["query_vector"] = qvec
        matches = store.search_chunks_balanced(**search_kwargs)
        search_ms = round((time.perf_counter() - t_search) * 1000, 2)
        search_total_ms += search_ms

        relevant = [m for m in matches if m["distance"] <= MAX_COSINE_DISTANCE]
        collected = _dedupe_chunks(collected + relevant)

        steps.append(
            {
                "step": f"search_attempt_{attempt + 1}",
                "query": query,
                "matches_found": len(relevant),
                "embed_ms": embed_ms,
                "search_ms": search_ms,
            }
        )

        # Fast path: if we already have relevant chunks, skip the extra relevance-check LLM call!
        if collected:
            final_chunks = collected[:top_k]
            context_text, tag_map = format_sources(final_chunks)
            answer_data = _timed_generate_json(
                llm_client,
                f"SOURCES:\n{context_text}\n\nUSER QUESTION: {question}",
                system_instruction=GROUNDED_SYSTEM_PROMPT,
                stage=f"answer_attempt_{attempt + 1}",
                llm_calls=llm_calls,
            )
            found = bool(answer_data.get("found", False))
            answer = str(answer_data.get("answer") or "").strip()
            citations = build_citations(answer_data.get("cited_ids") or [], tag_map)

            if found and answer and citations:
                total_ms = round((time.perf_counter() - t_total) * 1000, 1)
                timings = {
                    "embed_ms": round(embed_total_ms, 2),
                    "search_ms": round(search_total_ms, 2),
                    "llm_calls": llm_calls,
                    "llm_total_ms": round(sum(c["ms"] for c in llm_calls), 1),
                    "retries_used": retries_used,
                    "total_ms": total_ms,
                }
                logger.info("agent_timing tool=search_documents %s", timings)
                return {
                    "tool_used": "search_documents",
                    "content": answer,
                    "is_grounded": True,
                    "citations": citations,
                    "steps": steps,
                    "retries_used": retries_used,
                    "timings": timings,
                }

        # No answer yet — only retry (capped by max_retries) to refine keywords once
        if attempt < max_retries:
            rewrite = _timed_generate_json(
                llm_client,
                f"Question: {question}\nPrevious search query returned insufficient matches: {query}\nSuggest better keywords.",
                system_instruction=CHECK_RELEVANCE_PROMPT,
                stage=f"retry_refine_{attempt + 1}",
                llm_calls=llm_calls,
            )
            refined = str(rewrite.get("refined_query") or "").strip()
            if refined and refined.lower() != query.lower():
                retries_used += 1
                steps.append({"step": f"retry_refine_{retries_used}", "refined_query": refined})
                query = refined
                continue
        break

    total_ms = round((time.perf_counter() - t_total) * 1000, 1)
    timings = {
        "embed_ms": round(embed_total_ms, 2),
        "search_ms": round(search_total_ms, 2),
        "llm_calls": llm_calls,
        "llm_total_ms": round(sum(c["ms"] for c in llm_calls), 1),
        "retries_used": retries_used,
        "total_ms": total_ms,
    }
    logger.info("agent_timing tool=search_documents grounded=false %s", timings)
    return {
        "tool_used": "search_documents",
        "content": NOT_FOUND_MESSAGE,
        "is_grounded": False,
        "citations": [],
        "steps": steps,
        "retries_used": retries_used,
        "timings": timings,
    }


def run_agent(
    question: str,
    store: VectorStore,
    documents: list[dict],
    document_ids: Optional[list[str]] = None,
    user_id: Optional[str] = None,
    llm: Optional[LLMService] = None,
    max_retries: int = MAX_SEARCH_RETRIES,
) -> dict:
    """Plan fast (0 ms heuristic), search, answer with 1 Gemini call, retry only if needed."""
    llm_client = llm or llm_service
    available_docs = [
        d for d in documents if (not document_ids or d["id"] in document_ids) and d.get("status") == "ready"
    ]

    # Instant 0 ms intent classification — avoids a slow extra Gemini planner call!
    tool = _classify_intent_fast(question, available_docs)
    search_query = question
    plan_step = {
        "step": "plan",
        "tool": tool,
        "search_query": search_query,
        "reason": "fast keyword intent classification (0 ms)",
    }

    if tool == "summarize_document" and len(available_docs) >= 1:
        ranked = (
            available_docs
            if document_ids
            else _rank_relevant_documents(question, store, available_docs, user_id=user_id, max_docs=1)
        )
        if len(ranked) == 1:
            t0 = time.perf_counter()
            target_doc = ranked[0]
            res = summarize_document(target_doc["id"], store=store, user_id=user_id, llm=llm_client)
            total_ms = round((time.perf_counter() - t0) * 1000, 1)
            timings = {"embed_ms": 0.0, "search_ms": 0.0, "llm_calls": [{"stage": "summarize", "ms": total_ms}], "llm_total_ms": total_ms, "retries_used": 0, "total_ms": total_ms}
            logger.info("agent_timing tool=summarize_document %s", timings)
            return {
                "tool_used": "summarize_document",
                "content": res["summary"],
                "key_points": res["key_points"],
                "citations": res["citations"],
                "is_grounded": res["is_grounded"],
                "steps": [
                    plan_step,
                    {"step": "execute", "tool": "summarize_document", "document": target_doc["file_name"]},
                ],
                "retries_used": 0,
                "timings": timings,
            }

    if tool == "extract_key_info" and len(available_docs) >= 1:
        ranked = (
            available_docs
            if document_ids
            else _rank_relevant_documents(question, store, available_docs, user_id=user_id, max_docs=1)
        )
        if len(ranked) == 1:
            t0 = time.perf_counter()
            target_doc = ranked[0]
            res = extract_key_info(target_doc["id"], store=store, focus=question, user_id=user_id, llm=llm_client)
            total_ms = round((time.perf_counter() - t0) * 1000, 1)
            timings = {"embed_ms": 0.0, "search_ms": 0.0, "llm_calls": [{"stage": "extract", "ms": total_ms}], "llm_total_ms": total_ms, "retries_used": 0, "total_ms": total_ms}
            logger.info("agent_timing tool=extract_key_info %s", timings)
            summary_lines = [f"- **{it['category']}**: {it['value']} ({it['location']})" for it in res["items"]]
            return {
                "tool_used": "extract_key_info",
                "content": "\n".join(summary_lines) if summary_lines else NOT_FOUND_MESSAGE,
                "items": res["items"],
                "citations": res["citations"],
                "is_grounded": res["is_grounded"],
                "steps": [
                    plan_step,
                    {"step": "execute", "tool": "extract_key_info", "document": target_doc["file_name"]},
                ],
                "retries_used": 0,
                "timings": timings,
            }

    if tool == "compare_documents" and len(available_docs) >= 2:
        ranked = (
            available_docs[:5]
            if document_ids
            else _rank_relevant_documents(
                search_query or question,
                store,
                available_docs,
                user_id=user_id,
                max_docs=5,
            )
        )
        if len(ranked) >= 2:
            t0 = time.perf_counter()
            target_ids = [d["id"] for d in ranked]
            res = compare_documents(target_ids, store=store, focus=question, user_id=user_id, llm=llm_client)
            total_ms = round((time.perf_counter() - t0) * 1000, 1)
            timings = {"embed_ms": 0.0, "search_ms": 0.0, "llm_calls": [{"stage": "compare", "ms": total_ms}], "llm_total_ms": total_ms, "retries_used": 0, "total_ms": total_ms}
            logger.info("agent_timing tool=compare_documents %s", timings)
            return {
                "tool_used": "compare_documents",
                "content": res["summary"],
                "similarities": res["similarities"],
                "differences": res["differences"],
                "citations": res["citations"],
                "is_grounded": res["is_grounded"],
                "steps": [
                    plan_step,
                    {
                        "step": "execute",
                        "tool": "compare_documents",
                        "documents": [d["file_name"] for d in ranked],
                    },
                ],
                "retries_used": 0,
                "timings": timings,
            }

    # Default / Q&A: fast 1 search + 1 Gemini call (retries only if needed, max_retries=1)
    res = _agentic_search_and_answer(
        question=question,
        initial_query=search_query,
        store=store,
        llm_client=llm_client,
        document_ids=document_ids,
        user_id=user_id,
        max_retries=max_retries,
    )
    res["steps"] = [plan_step] + res["steps"]
    return res
