# CloudDesk

**CloudDesk** is an agentic RAG-based document management and knowledge discovery platform built as a final-year BSc Computer Science project.

- **Live App:** https://clouddesk-l948.onrender.com/
- **API Docs (Swagger):** https://clouddesk-api-tuoa.onrender.com/docs
- **GitHub:** https://github.com/Sreenidhi1628/CloudDesk

Upload PDF and DOCX files, organise them into folders, ask questions in a chat, generate summaries, extract key information, and compare documents side by side. Every answer comes **only** from your uploaded documents and shows the exact **file name** and **page number** (PDF) or **section title** (DOCX). If an answer is not in your files, CloudDesk clearly says so.

---

## Tech Stack

- **Frontend:** React 19, Vite, plain CSS, Lucide icons
- **Backend:** FastAPI (Python 3.14)
- **Database:** PostgreSQL (SQLAlchemy 2.x + `psycopg` v3)
- **File Storage:** Cloudinary (`resource_type="raw"`)
- **Vector Store:** ChromaDB (local persistent folder `backend/chroma_data/`)
- **LLM:** Google Gemini API (`google-genai` SDK, `gemini-helium` with fallback to `gemini-3.5-flash-lite`)
- **Auth:** `bcrypt` password hashing + HS256 JWT bearer tokens

---

## Project Structure

```text
CloudDesk/
├── docs/                  # Phase 1 planning docs (requirements, architecture, DB, API, plan)
├── backend/
│   ├── main.py            # FastAPI app and all /api/v1 endpoints
│   ├── requirements.txt
│   ├── .env.example       # Template for secrets (copy to backend/.env)
│   ├── services/
│   │   ├── auth_service.py        # bcrypt + JWT helpers
│   │   ├── db.py                  # SQLAlchemy ORM models (7 tables)
│   │   ├── cloudinary_service.py  # Raw PDF/DOCX cloud upload & delete
│   │   ├── parser_service.py      # PDF (page) & DOCX (section) extractors
│   │   ├── chunker_service.py     # Overlapping chunk splitter with metadata
│   │   ├── vector_service.py      # ChromaDB wrapper with per-user filtering
│   │   ├── llm_service.py         # Gemini API wrapper with JSON mode & fallback
│   │   ├── rag_service.py         # Grounded Q&A & citation verification
│   │   └── agent_service.py       # Plan -> Search -> Check -> Retry loop & tools
│   └── tests/
│       ├── test_phase3.py         # Parsing, chunking, ChromaDB indexing
│       ├── test_phase4.py         # Grounded Q&A, refusal, live Gemini test
│       ├── test_phase5.py         # Agent retry cap, summarize, extract, compare
│       └── test_phase7.py         # Auth hashing & strict per-user isolation
└── frontend/
    ├── package.json
    ├── vite.config.js
    └── src/
        ├── api.js         # API client with JWT Authorization header
        ├── App.jsx        # Login/Register + 3-pane workspace
        └── index.css
```

---

## Setup & Running Locally

### 1. Configure Environment Variables

Copy `backend/.env.example` to **`backend/.env`** (never commit `.env`):

```env
GEMINI_API_KEY=your_gemini_api_key
GEMINI_MODEL=gemini-helium

DATABASE_URL=postgresql://user:password@host/database

JWT_SECRET_KEY=your_long_random_secret

CLOUDINARY_CLOUD_NAME=your_cloud_name
CLOUDINARY_API_KEY=your_api_key
CLOUDINARY_API_SECRET=your_api_secret
```

### 2. Start the Backend

```powershell
cd backend
.\venv\Scripts\uvicorn.exe main:app --reload
```

- API base URL: `http://127.0.0.1:8000/api/v1`
- Interactive Swagger docs: `http://127.0.0.1:8000/docs`

### 3. Start the Frontend

Open a second terminal:

```powershell
cd frontend
npm install
npm run dev
```

- Open `http://localhost:5173` in your browser. Vite proxies `/api` requests to `http://127.0.0.1:8000`.

---

## Running Tests & Build Checks

### Backend Test Suite

```powershell
.\backend\venv\Scripts\pytest.exe backend/tests -v
```

### Frontend Production Build

```powershell
cd frontend
npm run build
```

---

## Key Features & Grounding Rules

- **Strict Per-User Isolation:** Every PostgreSQL query and ChromaDB vector query filters by the authenticated user's `user_id`.
- **Citation Verification:** Every chunk passed to Gemini is tagged (`[C1 | file.pdf | Page 2]`). Cited IDs returned by the LLM are verified against the actually retrieved chunks before returning to the user, preventing invented filenames or pages.
- **Refusal When Not Found:** If no chunk passes the cosine-distance relevance check (or Gemini reports `found: false`), CloudDesk responds: *"I could not find this information in your uploaded documents."*
- **Bounded Agentic Loop:** The agent plans a tool (`search_documents`, `summarize_document`, `extract_key_info`, or `compare_documents`), checks retrieval sufficiency, and retries query refinement at most `MAX_SEARCH_RETRIES = 2` times.
