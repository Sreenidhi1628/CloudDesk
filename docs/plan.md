# CloudDesk — Folder Structure & Development Plan (Phase 1)

This plan breaks CloudDesk into **6 manageable phases** sized for one final-year BSc Computer Science student. Each phase ends with a testable milestone so you always have working software.

---

## 1. Proposed Repository Folder Structure

```text
CloudDesk/
├── docs/                          # Phase 1 planning docs (already created)
│   ├── requirements.md
│   ├── architecture.md
│   ├── database.md
│   ├── api.md
│   └── plan.md
│
├── backend/                       # FastAPI (Python 3.12)
│   ├── app/
│   │   ├── main.py                # FastAPI app entry point, CORS, routers
│   │   ├── core/
│   │   │   ├── config.py          # Environment settings (Pydantic BaseSettings)
│   │   │   ├── security.py        # Password hashing & JWT helpers
│   │   │   └── database.py        # SQLAlchemy engine & session dependency
│   │   ├── models/                # SQLAlchemy ORM models (7 tables)
│   │   │   ├── user.py
│   │   │   ├── folder.py
│   │   │   ├── document.py
│   │   │   ├── chunk.py
│   │   │   ├── chat.py
│   │   │   └── insight.py
│   │   ├── schemas/               # Pydantic request/response schemas
│   │   │   ├── auth.py
│   │   │   ├── folder.py
│   │   │   ├── document.py
│   │   │   ├── chat.py
│   │   │   └── ai.py
│   │   ├── api/
│   │   │   └── v1/
│   │   │       ├── router.py      # Combines all v1 routers
│   │   │       ├── health.py
│   │   │       ├── auth.py
│   │   │       ├── folders.py
│   │   │       ├── documents.py
│   │   │       ├── chat.py
│   │   │       └── ai.py          # summarize, extract, compare, insights
│   │   ├── services/              # Core business logic & integrations
│   │   │   ├── cloudinary_service.py
│   │   │   ├── parser_service.py      # PDF (page) & DOCX (section) extraction
│   │   │   ├── chunker_service.py     # Overlapping chunk splitter
│   │   │   ├── embedding_service.py   # Local sentence-transformers wrapper
│   │   │   ├── vector_service.py      # ChromaDB PersistentClient CRUD & search
│   │   │   ├── ingestion_service.py   # Orchestrates background processing
│   │   │   ├── llm_service.py         # Provider-agnostic LLM API client
│   │   │   └── agent_service.py       # Tool router + grounded RAG prompts
│   │   └── tests/                 # Pytest unit & API tests
│   │       ├── test_auth.py
│   │       ├── test_folders_docs.py
│   │       ├── test_parser_chunker.py
│   │       └── test_rag_grounding.py
│   ├── alembic/                   # Database migrations
│   ├── alembic.ini
│   ├── chroma_data/               # Local persistent ChromaDB (gitignored)
│   ├── requirements.txt
│   └── .env.example
│
├── frontend/                      # React + Vite + Tailwind CSS
│   ├── src/
│   │   ├── main.jsx
│   │   ├── App.jsx
│   │   ├── api/
│   │   │   └── client.js          # Axios/Fetch wrapper with JWT header
│   │   ├── context/
│   │   │   └── AuthContext.jsx    # Logged-in user & token state
│   │   ├── components/
│   │   │   ├── Layout.jsx         # Sidebar + main workspace shell
│   │   │   ├── FolderTree.jsx     # Create/rename/delete folders
│   │   │   ├── DocumentList.jsx   # Upload button, status badges, actions
│   │   │   ├── CitationBadge.jsx  # Clickable source pill (file + page/section)
│   │   │   ├── ChatWindow.jsx     # Messages, scope selector, input box
│   │   │   └── InsightPanel.jsx   # Summary / Key Info / Comparison viewer
│   │   └── pages/
│   │       ├── LoginPage.jsx
│   │       ├── RegisterPage.jsx
│   │       ├── DashboardPage.jsx  # Main 3-pane CloudDesk workspace
│   │       └── ComparePage.jsx    # Select 2–5 docs and compare side by side
│   ├── index.html
│   ├── package.json
│   └── .env.example
│
├── .gitignore
└── README.md
```

> **Plain-language note:** Keeping `services/` separate from `api/v1/` means your route handlers stay short and readable, while parsing, ChromaDB, Cloudinary, and LLM calls can each be tested on their own.

---

## 2. Phased Build Plan & Testing Checklists

### Phase 1 — Planning & Design *(Current Phase)*
- [x] `docs/requirements.md` reviewed and approved
- [x] `docs/architecture.md` Mermaid diagrams reviewed and approved
- [x] `docs/database.md` schema and relationships reviewed
- [x] `docs/api.md` endpoints and sample payloads reviewed
- [x] `docs/plan.md` folder structure and milestones agreed

---

### Phase 2 — Backend Foundation, Database & Auth
**Goal:** Working FastAPI server connected to PostgreSQL with migrations and JWT auth.

**Deliverables:**
- FastAPI skeleton, `.env.example`, SQLAlchemy models for all 7 tables, initial Alembic migration
- `GET /api/v1/health`
- `POST /auth/register`, `POST /auth/login`, `GET /auth/me`

**Testing Checklist:**
- [ ] `GET /api/v1/health` returns `200 OK` with `"database": "connected"`
- [ ] Registering a new user returns `201 Created` and hashes password (never plaintext in DB)
- [ ] Registering with a duplicate email returns `400 Bad Request`
- [ ] Logging in with valid credentials returns a JWT; wrong password returns `401`
- [ ] `GET /api/v1/auth/me` works with a valid token and fails with `401` without one
- [ ] Swagger UI (`/docs`) renders cleanly

---

### Phase 3 — Folders, Cloudinary Upload & Document Ingestion
**Goal:** Users can organise folders, upload PDF/DOCX files, and see them indexed in ChromaDB.

**Deliverables:**
- Folder CRUD endpoints (`/folders`)
- Cloudinary integration (`cloudinary_service.py`)
- PDF & DOCX parsers (`parser_service.py`) + chunker (`chunker_service.py`)
- Embedding + ChromaDB storage (`embedding_service.py`, `vector_service.py`)
- Document endpoints (`/documents/upload`, list, detail, update, download, delete)

**Testing Checklist:**
- [ ] Create, rename, nest, and delete folders via API
- [ ] Upload a valid text-based `.pdf` → returns `202`, uploads to Cloudinary, transitions `pending → processing → ready`
- [ ] Upload a valid `.docx` → extracts heading-based `section_title` correctly
- [ ] Upload an unsupported file (e.g., `.txt` or `.exe`) or > 10 MB file → rejected with `400`
- [ ] Confirm `document_chunks` rows in PostgreSQL match ChromaDB vectors (`chroma_id`)
- [ ] Confirm deleting a document removes it from PostgreSQL, Cloudinary, **and** ChromaDB
- [ ] Confirm User A cannot view, download, move, or delete User B's folders or documents

---

### Phase 4 — Agentic RAG Chat, Summary, Extraction & Comparison
**Goal:** Core intelligence works end to end with strict grounding and verified citations.

**Deliverables:**
- Provider-agnostic `llm_service.py`
- `agent_service.py` routing between `search_documents`, `summarize_document`, `extract_key_info`, and `compare_documents`
- Grounded prompt templates + similarity threshold + citation verification
- Chat session/message endpoints (`/chat/sessions...`)
- Direct AI action endpoints (`/ai/summarize`, `/ai/extract`, `/ai/compare`, `/insights`)

**Testing Checklist:**
- [ ] Ask a question whose answer **is** in an uploaded PDF → answer is accurate and cites the exact `file_name` and `Page X`
- [ ] Ask a question whose answer **is** in an uploaded DOCX → answer cites `file_name` and `Section: <Heading>`
- [ ] Ask an unrelated question (e.g., *"What is the capital of France?"* when not in docs) → returns *"I could not find this information in your uploaded documents."* with `is_grounded: false` and `citations: []`
- [ ] Scope a question to a specific folder/document → only chunks from that scope are retrieved
- [ ] Test **cross-user isolation** in ChromaDB → User B's documents never appear in User A's answers
- [ ] Generate `brief` and `detailed` summaries → saved to `document_insights`
- [ ] Extract key info (dates, amounts, action items) → returns valid structured JSON with citations
- [ ] Compare 2 PDF/DOCX documents → returns similarities, differences, and citations from both files
- [ ] Confirm no fabricated citation tags appear in any API response

---

### Phase 5 — React Frontend Integration
**Goal:** Clean, responsive, easy-to-use UI connected to all backend APIs.

**Deliverables:**
- Auth pages (Login & Register) with JWT persistence
- Dashboard workspace: folder sidebar, document list with upload & status polling, chat window, citation panel
- Dedicated Summary, Key Info Extraction, and Compare views
- Saved insights viewer

**Testing Checklist:**
- [ ] Register, log in, refresh page (stays logged in), and log out
- [ ] Create/rename/delete folders and move a document between folders
- [ ] Upload a PDF and DOCX → UI shows processing badge and automatically updates to `Ready`
- [ ] Send a chat question → displays answer + clickable citation badges showing file name, page/section, and snippet
- [ ] Send an out-of-scope question → UI clearly shows the "not found in your documents" state
- [ ] Trigger Summarise, Extract Key Info, and Compare → outputs render cleanly with citations
- [ ] Test layout on desktop (1440px), laptop (1280px), and narrow/mobile viewport (375px)
- [ ] Verify friendly error messages when backend is offline or upload fails

---

### Phase 6 — Polish, End-to-End Testing & Demo Prep
**Goal:** Stable, documented, viva-ready project.

**Testing Checklist:**
- [ ] Prepare a small set of clean demo PDFs and DOCX files (e.g., sample project report + 2 contracts/papers)
- [ ] Run automated `pytest` suite — all tests pass
- [ ] Run a full manual demo walkthrough: upload → organise → ask grounded Q&A → test refusal → summarise → extract → compare → delete
- [ ] Write root `README.md` with clear setup instructions (`.env`, Postgres, Cloudinary, LLM key, ChromaDB, run commands)
- [ ] Verify no secrets (`.env`, API keys) are tracked in Git
