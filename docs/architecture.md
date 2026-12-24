# CloudDesk — System Architecture (Phase 1)

## 1. High-Level Overview

CloudDesk uses a straightforward **3-layer architecture** that is easy for one student to run locally, debug, and deploy:

1. **Frontend (React):** Lets users manage folders/files, ask questions in chat, trigger summaries/extractions/comparisons, and inspect clickable citations.
2. **Backend (FastAPI, Python 3.12):** Handles authentication, file uploads, background text extraction & chunking, ChromaDB vector search, agentic tool routing, and calls to the external LLM API.
3. **Storage & AI Services:**
   - **PostgreSQL** — structured data (users, folders, documents, chunk previews, chat history, cached insights).
   - **Cloudinary** — durable cloud storage for the original PDF and DOCX files.
   - **ChromaDB** — persistent local vector store for semantic search across document chunks.
   - **Embedding model** — local `sentence-transformers` model (`all-MiniLM-L6-v2`) to convert chunks and questions into vectors without extra API cost.
   - **LLM API** — provider-agnostic OpenAI-compatible wrapper (works with Gemini, OpenAI, Groq, etc.).

---

## 2. System Architecture Diagram

```mermaid
flowchart LR
    User["User (Browser)"] --> React["React Frontend (Vite + Tailwind)"]
    React -->|"REST API + JWT"| FastAPI["FastAPI Backend (Python 3.12)"]

    FastAPI --> Postgres[("PostgreSQL\nUsers, Folders, Metadata,\nChats, Insights")]
    FastAPI --> Cloudinary["Cloudinary\nOriginal PDF & DOCX Files"]
    FastAPI --> Chroma[("ChromaDB (Local Persistent)\nChunk Vectors & Metadata")]
    FastAPI --> Embedder["Embedding Model\n(all-MiniLM-L6-v2)"]
    FastAPI --> LLM["LLM API\n(OpenAI-compatible)"]
```

---

## 3. Flow 1: Document Upload & Processing (Ingestion)

When a user uploads a file, we save the file quickly and run the slower parsing/embedding steps in the background using FastAPI's built-in `BackgroundTasks`. That way the browser does not freeze while a large PDF is being indexed.

```mermaid
sequenceDiagram
    actor U as User
    participant FE as React Frontend
    participant API as FastAPI Backend
    participant CLD as Cloudinary
    participant DB as PostgreSQL
    participant BG as Background Task
    participant CH as ChromaDB

    U->>FE: Select PDF/DOCX + Folder
    FE->>API: POST /api/v1/documents/upload
    API->>API: Validate extension (.pdf/.docx) & size (<= 10 MB)
    API->>CLD: Upload raw file
    CLD-->>API: Return public_id & secure_url
    API->>DB: Insert document row (status = "pending")
    API-->>BG: Queue process_document(document_id)
    API-->>FE: 202 Accepted (document metadata + status)

    BG->>DB: Update status = "processing"
    BG->>BG: Extract text page-by-page (PDF)\nor section-by-section (DOCX)
    BG->>BG: Split text into overlapping chunks\nwith file_name & page/section metadata
    BG->>BG: Generate embeddings for each chunk
    BG->>CH: Store vectors + metadata (user_id, doc_id, location)
    BG->>DB: Save chunk previews in document_chunks
    BG->>DB: Update status = "ready" (or "failed" + error_message)

    FE->>API: Poll GET /api/v1/documents/{id}
    API-->>FE: Return status = "ready"
```

### Why this design?
- **FastAPI `BackgroundTasks` instead of Celery/Redis:** No extra broker container or worker service needed for a solo student project. If the server crashes mid-processing, the status stays `processing`/`failed` and the user can simply re-upload or retry.
- **Keep original file in Cloudinary:** Keeps the backend server stateless with respect to uploaded files and makes downloading original documents easy.
- **Store `page_number` / `section_title` during parsing:** Citations can only be reliable if we capture the exact location *before* splitting the text into chunks.
- **Save lightweight `document_chunks` rows in PostgreSQL:** Makes it easy to inspect chunks in SQL/pgAdmin and cross-check citations without querying ChromaDB manually.

---

## 4. Flow 2: Question Answering & Agentic Tool Routing

When a user sends a chat message, FastAPI uses a simple, transparent **agentic router** instead of an unpredictable multi-agent loop. It picks one tool, runs it strictly against the user's documents, and returns the answer with structured citations.

```mermaid
sequenceDiagram
    actor U as User
    participant FE as React Frontend
    participant API as FastAPI Backend
    participant DB as PostgreSQL
    participant AG as Agent Router
    participant CH as ChromaDB
    participant LLM as LLM API

    U->>FE: Ask question (optional doc/folder filter)
    FE->>API: POST /api/v1/chat/sessions/{id}/messages
    API->>DB: Save user message
    API->>DB: Load recent chat history (short window)
    API->>AG: Route intent + selected scope

    AG->>LLM: Classify intent & pick tool\n(search | summarize | extract | compare)
    LLM-->>AG: Chosen tool + structured parameters

    alt Tool: search_documents
        AG->>CH: Vector search filtered by user_id\n(+ optional folder_id / document_ids)
        CH-->>AG: Top-K chunks + distance scores
        AG->>AG: Filter out low-relevance chunks\n(similarity threshold check)
    else Tool: summarize_document / extract_key_info
        AG->>DB: Fetch ordered chunks for target document
        DB-->>AG: Document chunks + page/section tags
    else Tool: compare_documents
        AG->>CH: Retrieve matching chunks per selected document
        CH-->>AG: Grouped chunks labeled by file_name & location
    end

    alt No relevant chunks found
        AG-->>API: Refusal message ("Not found in your documents")\nis_grounded = false, citations = []
    else Relevant chunks available
        AG->>LLM: Strict grounded prompt + tagged chunks\n([Source: file.pdf, Page 4])
        LLM-->>AG: Answer + cited source IDs
        AG->>AG: Validate citations match retrieved chunks
        AG-->>API: Answer, citations, tool_used, is_grounded = true
    end

    API->>DB: Save assistant message + citations
    API-->>FE: 200 OK (answer + citations)
    FE-->>U: Display answer with clickable source badges
```

---

## 5. Key Grounding Safeguards

To ensure answers come *only* from the user's documents:

1. **Per-user ChromaDB filtering:** Every vector query always includes `where={"user_id": current_user.id}` so documents from different users can never leak into a prompt.
2. **Relevance threshold:** If retrieved chunks are too far from the question in vector space, CloudDesk skips calling the LLM and returns a clear *"not found"* answer immediately (saves API cost and prevents hallucinations).
3. **Tagged context:** Every chunk sent to the LLM is prefixed with an explicit tag such as `[C1 | report.pdf | Page 4]` or `[C2 | syllabus.docx | Section: Grading Policy]`.
4. **System prompt rule:** The LLM is explicitly instructed not to use outside knowledge, not to guess, and to cite only the provided tags.
5. **Citation verification:** The backend maps cited tag IDs (`C1`, `C2`, ...) back to the exact chunks retrieved in that turn before returning them to React—so the LLM cannot invent a fake file name or page number.

---

## 6. Key Technical Decisions Summary

| Decision | Choice | Plain-Language Reason |
| :--- | :--- | :--- |
| **Vector DB mode** | ChromaDB `PersistentClient` (local folder) | Zero extra servers or paid subscriptions; persists across restarts. |
| **Embeddings** | `sentence-transformers/all-MiniLM-L6-v2` | Free, fast on CPU, decent quality for English academic/office documents. Swappable later via config. |
| **LLM Integration** | Single `llm_service.py` wrapper | Keeps the app independent of one vendor; change API key/base URL in `.env` to switch models. |
| **PDF Parsing** | `PyMuPDF` (`fitz`) *(or `pypdf` fallback)* | Fast and preserves accurate page-by-page text boundaries. |
| **DOCX Parsing** | `python-docx` | Reads paragraphs and Heading styles cleanly so we can track `section_title`. |
| **Background Jobs** | FastAPI `BackgroundTasks` | Built into FastAPI; avoids Redis/Celery complexity for a single-student app. |
| **Insight Caching** | Save results in PostgreSQL (`document_insights`) | Avoids paying for repeated LLM calls for the same summary, extraction, or comparison. |
