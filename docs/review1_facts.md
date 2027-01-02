# CloudDesk — Review 1 Fact Sheet

This document summarizes **CloudDesk** exactly as implemented in the current codebase, written in plain language for project review and presentation. No API keys or secrets are included.

---

## 1. Tech Stack

- **Frontend:** React 19, Vite, plain CSS, Lucide icons (hosted as a static site on Render)
- **Backend:** FastAPI on Python 3.14 (hosted as a web service on Render)
- **Database & Vector Search:** PostgreSQL on **Neon** with the **`pgvector`** extension (`0.8.7`), accessed via SQLAlchemy 2.x and `psycopg` v3
- **Original File Storage:** **Cloudinary** (`resource_type="raw"`)
- **LLM (Answers, Summaries, Extraction, Comparison):** Google Gemini API via the official `google-genai` SDK
  - Primary model: `gemini-helium` (`thinking_level="minimal"`)
  - Fallback model: `gemini-3.5-flash-lite`
- **Embeddings:** Google Gemini Embeddings API (`gemini-embedding-001`, 768 dimensions)
- **Authentication:** `bcrypt` password hashing (12 rounds), HS256 JWT tokens (`PyJWT`), and Google Identity Services (ID token verification via `google-auth`)
- **Password Reset Email:** **Brevo HTTPS Email API** (`https://api.brevo.com/v3/smtp/email`, not SMTP)
- **Voice Features:** Browser Web Speech API (`SpeechRecognition` / `webkitSpeechRecognition`) and `speechSynthesis` (`en-IN`)
- **Testing:** `pytest` (unit, integration, mock, and live Gemini tests) + Vite production build
- **Deployment:** GitHub (`main`) connected to Render (auto-deploys frontend and backend)

**Live links:**
- Web App: `https://clouddesk-l948.onrender.com`
- Backend API / Docs: `https://clouddesk-api-tuoa.onrender.com` (`/docs`)

---

## 2. Modules and Main Files

### Backend (`backend/`)
| File | Responsibility |
| :--- | :--- |
| `main.py` | FastAPI app, CORS, branded HTML home page (`/`), OpenAPI `/docs` metadata, auth middleware, and all `/api/v1` endpoints. |
| `services/db.py` | SQLAlchemy models for all 8 PostgreSQL tables, connection pooling, `pgvector` extension setup, and safe non-destructive schema upgrades in `init_db()`. |
| `services/auth_service.py` | `bcrypt` password hashing/checking, JWT token creation/validation, and Google ID token verification. |
| `services/email_service.py` | Sends password reset emails through Brevo's HTTPS API. |
| `services/cloudinary_service.py` | Uploads raw PDF/DOCX files, deletes files, and generates signed download URLs (used for restricted PDF delivery). |
| `services/parser_service.py` | Extracts text page by page from PDFs (`pypdf`) and section by section from DOCX files using Heading styles (`python-docx`, including table text). |
| `services/chunker_service.py` | Splits extracted text into overlapping chunks while keeping file name and page/section metadata. |
| `services/embedding_service.py` | Calls Gemini `gemini-embedding-001` (768-dim) in batches with exponential backoff for rate limits (`429`/`503`). |
| `services/vector_service.py` | `PgVectorStore`: stores embeddings atomically in PostgreSQL, deletes chunks, performs per-user cosine-distance search and balanced multi-document retrieval. |
| `services/llm_service.py` | Gemini API wrapper with JSON mode, 20-second timeout, 3 retries with increasing delays on `503`/`429`, automatic fallback to `gemini-3.5-flash-lite`, and friendly user-facing errors. |
| `services/rag_service.py` | Grounded Q&A prompts, source tagging (`[C1 | file.pdf | Page 2]`), citation verification, and `"not found"` refusal rule. |
| `services/agent_service.py` | Fast-path agent logic (1 search + 1 Gemini call for simple questions), bounded retry loop (`MAX_SEARCH_RETRIES = 1`), timing logs, and tools for summarise, extract, and compare. |
| `reindex_from_cloudinary.py` | One-time safe CLI script to re-index existing Cloudinary files into Neon `pgvector` without deleting any records or files. |
| `requirements.txt` | Pinned Python dependencies (`pgvector==0.5.1`, no `chromadb`). |

### Frontend (`frontend/src/`)
| File | Responsibility |
| :--- | :--- |
| `api.js` | Fetch wrapper that attaches the JWT bearer token and exposes functions for auth, Google sign-in, password reset, folders, documents, chat, AI tools, and server wake-up ping. |
| `App.jsx` | Complete UI: Welcome page, split-screen Sign-in / Create-account (with Google button & one-time password link), Forgot/Reset password screens, dark sidebar with folders & profile, drag-and-drop document list, chat workspace, citation chips, Retry button, Voice mode, mic input, and read-aloud speaker buttons. |
| `index.css` | Study-desk / library design system (`Newsreader` serif headings, `Source Sans 3` body text, warm off-white light mode, warm charcoal dark mode, single deep forest green accent, thin borders, mobile drawer layout). |
| `main.jsx` | React entry point. |

---

## 3. Document Upload Flow

1. User drags & drops or picks a `.pdf` or `.docx` file (max **10 MB**; empty or unsupported files are rejected with `400`).
2. Original file is uploaded to **Cloudinary** as a raw resource (`clouddesk/<user_id>/<document_id>`).
3. A row is saved in PostgreSQL `documents` with `status = "processing"`.
4. Text is extracted page by page (PDF) or section by section (DOCX), then split into overlapping chunks.
5. **All** chunks are embedded with Gemini (`gemini-embedding-001`, 768 dims, `task_type="RETRIEVAL_DOCUMENT"`) in batches of 20 with exponential backoff on rate limits.
6. Only when **every** chunk embeds successfully are all chunk rows saved atomically to `document_chunks` in a single transaction.
7. The document is then marked `status = "ready"` (with `chunk_count`, `page_count` or `section_count`). If parsing or embedding fails, no partial chunks are saved and the document is marked `status = "failed"` with a readable `error_message`.
8. The temporary local file is deleted in a `finally` block.
9. Deleting a document removes its chunks from PostgreSQL, deletes the raw file from Cloudinary, and deletes the `documents` row.

---

## 4. Question-Answering Flow

1. User asks a question in chat (by typing, mic button, or Voice mode).
2. By default, CloudDesk searches **all** of the logged-in user's `ready` documents automatically (ticking checkboxes is optional to narrow the search).
3. The question is embedded **once** using `gemini-embedding-001` (`task_type="RETRIEVAL_QUERY"`).
4. `PgVectorStore.search_chunks_balanced(...)` runs a `pgvector` cosine-distance search strictly filtered by `Document.user_id` and `Document.status == "ready"`.
5. Chunks with cosine distance greater than **`0.45`** (calibrated on live Gemini embeddings) are discarded as irrelevant.
6. If no chunks pass, CloudDesk returns `"I could not find this information in your uploaded documents."` (`is_grounded: false`, empty citations) without calling the LLM.
7. Relevant chunks are tagged `[C1 | file_name | Page X or Section: Heading]` and sent to Gemini with strict grounding rules:
   - Use only facts stated in the provided sources.
   - Never ask the user to choose a document.
   - Combine facts across multiple files and explain disagreements when documents conflict.
   - Return cited tag IDs in JSON.
8. Backend verifies every returned tag ID against the actually retrieved chunks so Gemini cannot invent fake file names or page numbers.
9. Verified citations (`file_name`, `location`, `snippet`) are returned as clickable chips in the UI.

---

## 5. Agent Logic

- **Fast-path intent check (0 ms):** Uses lightweight regex matching (`_classify_intent_fast`) to pick among 4 tools without paying for a slow extra Gemini planner call:
  1. `search_documents` (default Q&A)
  2. `summarize_document`
  3. `extract_key_info`
  4. `compare_documents`
- **1 search + 1 Gemini call for simple questions:** When the first balanced search finds relevant chunks, CloudDesk skips the separate relevance-check LLM call and goes straight to one grounded answer call.
- **Bounded retry loop (`MAX_SEARCH_RETRIES = 1`):** Only retries once (refining search keywords) when the first attempt finds no chunks or cannot answer.
- **Automatic document ranking:** When the user asks to compare/summarise/extract without ticking checkboxes, `_rank_relevant_documents` ranks ready documents using vector similarity plus filename keyword overlap (ignoring unrelated documents).
- **Resilience:** Each Gemini call has a **20-second timeout**, retries `503`/`429`/timeout errors up to **3 times** with increasing delays (`1 s → 2 s → 4 s`), and falls back automatically to `gemini-3.5-flash-lite`. Users see a short friendly message with a **Retry** button, never raw error JSON.
- **Timing logs:** Logs `embed_ms`, `search_ms`, per-call LLM duration, `retries_used`, and `total_ms` to Render logs and returns a `timings` object.

---

## 6. Chunking, Embeddings, and Search

- **Chunking:** ~800 characters per chunk with **120-character overlap**, breaking cleanly on word spaces. Each chunk stores `document_id`, `user_id`, `chunk_index`, `page_number` (PDF) or `section_title` (DOCX), and text.
- **Embeddings:** `gemini-embedding-001` with `output_dimensionality=768` (L2-normalized). Same model family and dimensions for both documents and questions; zero local ML model weights in RAM (fits easily inside Render's 512 MB free tier).
- **Vector storage:** Stored permanently in Neon PostgreSQL (`document_chunks.embedding` as native `pgvector` `vector(768)` — **no** silent fallback to JSON or text, and **no** ephemeral local ChromaDB disk).
- **Balanced multi-document search:** Over-fetches top candidates, keeps up to **2 best chunks per document** in the first pass (so one large PDF cannot crowd out smaller files like `CloudDesk.pdf`), and appends overflow chunks only after the balanced pass.

---

## 7. Database Tables and Relationships (PostgreSQL)

All 8 tables are managed via SQLAlchemy in `backend/services/db.py`:

| Table | Purpose & Key Columns |
| :--- | :--- |
| `users` | Accounts: `id`, `email` (unique), `password_hash` (nullable for Google-only users), `google_sub` (unique, nullable), `full_name`, `role`, timestamps. |
| `folders` | Private folders (supports nesting via self-referencing `parent_id`): `id`, `user_id` (FK → `users`), `parent_id` (FK → `folders`), `name`. |
| `documents` | File metadata & processing status: `id`, `user_id` (FK → `users`), `folder_id` (FK → `folders`, nullable), `file_name`, `file_type`, `file_size_bytes`, `cloudinary_public_id`, `cloudinary_url`, `page_count`, `section_count`, `chunk_count`, `status` (`processing`/`ready`/`failed`), `error_message`. |
| `document_chunks` | Indexed chunks + vectors: `id`, `document_id` (FK → `documents`, cascade delete), `user_id` (FK → `users`), `chroma_id` (unique chunk key), `chunk_index`, `page_number`, `section_title`, `content_preview`, `embedding` (`vector(768)`). |
| `chat_sessions` | Saved chat sessions: `id`, `user_id` (FK → `users`), `title`, timestamps. |
| `chat_messages` | Messages with citations: `id`, `session_id` (FK → `chat_sessions`, cascade delete), `role`, `content`, `mode`, `tool_used`, `is_grounded`, `citations` (JSON). |
| `document_insights` | Saved summaries, extractions, and comparisons: `id`, `user_id` (FK → `users`), `document_id` (FK → `documents`, nullable for comparisons), `insight_type`, `source_document_ids` (JSON), `result` (JSON). |
| `password_reset_tokens` | Single-use reset tokens: `id`, `user_id` (FK → `users`, cascade delete), `token_hash` (unique SHA-256 hex), `expires_at`, `used_at`, `created_at`. |

**Main relationships:**
- One `user` owns many `folders`, `documents`, `document_chunks`, `chat_sessions`, `document_insights`, and `password_reset_tokens`.
- One `folder` can contain many subfolders and many `documents`.
- One `document` splits into many `document_chunks` (with cascade delete).
- One `chat_session` contains many `chat_messages` (with cascade delete).

---

## 8. Authentication

1. **Email & Password:**
   - Passwords hashed with **`bcrypt`** (default 12 rounds, never stored in plaintext).
   - Login issues a signed **HS256 JWT** (24-hour expiry) sent as `Authorization: Bearer <token>`.
   - Google-only accounts have `password_hash = None`; attempting password login returns a clear message pointing to Google sign-in.
2. **Continue with Google (Google Identity Services):**
   - Frontend loads Google's GIS button using only the public client ID (`VITE_GOOGLE_CLIENT_ID`). **No client secret is used.**
   - Backend verifies the Google ID token cryptographically (`google-auth`): signature, audience (`GOOGLE_CLIENT_ID`), issuer (`accounts.google.com` / `https://accounts.google.com`), expiry, and `email_verified == True`.
   - New Google users get a passwordless account linked by immutable `google_sub`.
   - If the email already belongs to a password account, the backend returns `409 Conflict` and the UI asks for that **existing password once** before linking Google.
3. **Forgot Password / Reset Password:**
   - Sends a reset link (`${FRONTEND_URL}/?reset_token=<token>`) via **Brevo's HTTPS API** (`BREVO_API_KEY`, `MAIL_FROM`, `FRONTEND_URL`).
   - Random 256-bit token stored only as a **SHA-256 hash**, **single-use**, expires in **30 minutes**; earlier unused tokens for that user are invalidated.
   - Always returns the **exact same message** whether or not the email is registered (prevents account enumeration).
   - Rate-limited to **3 requests per 15 minutes** per IP and per email (`429`).

---

## 9. Voice Features (Frontend Only)

- **Mic input button:** Uses browser Web Speech API in **English (India)** (`en-IN`). Places spoken words into the chat box so the user can review/edit before sending. Handles unsupported browsers, denied mic access, silence, and missing microphones cleanly.
- **Read-aloud speaker button:** Every assistant answer has a **Listen / Stop** button powered by `window.speechSynthesis` (preferring an `en-IN` voice). Skips citation chips, snippets, file/page tags, and `[C1]` markers when reading.
- **Voice mode switch:** Hands-free loop — **Listening** → sends spoken question to the existing agent (**Thinking**) → reads the answer aloud (**Speaking**, mic paused so it never listens to itself) → **Listening** again. Includes a clear status bar, a prominent **Stop** button, and keeps typing available at all times.

---

## 10. Security Measures

- **Passwords:** `bcrypt` (12 rounds), never plaintext.
- **Secrets management:** All keys live in gitignored `backend/.env` / `frontend/.env` and Render Environment variables; only placeholder `.env.example` files are committed.
- **Per-user isolation:** Every folder, document, chunk, insight, and `pgvector` search filters by the authenticated user's ID.
- **CORS:** Restricted explicitly to `https://clouddesk-l948.onrender.com` and `http://localhost:5173`.
- **Upload validation:** Only `.pdf` and `.docx`, max **10 MB**, streamed in 1 MB chunks, base filename sanitized (`Path(name).name`) to prevent path traversal, empty files rejected.
- **Reset-token safety:** Random 256-bit tokens, SHA-256 hashed in DB, 30-minute expiry, single-use, generic response, and rate-limited (`429`).
- **Google token safety:** Full server-side ID token verification (signature, audience, issuer, expiry, verified email) plus one-time password confirmation before linking an existing password account.
- **Citation integrity:** LLM-cited tags are verified against actually retrieved chunks before returning to the frontend.
- **Safe error messages:** Raw Gemini/Brevo error payloads are never shown to users.

---

## 11. Unfinished / Known Limitations

- **Scanned image-only PDFs (no OCR):** PDFs without selectable text (e.g., `SKonicaMFD26121016420.pdf`) are marked `failed` with a clear message.
- **Chat history persistence in the UI:** `chat_sessions` and `chat_messages` tables and session endpoints exist in the backend, but the React frontend currently holds the active chat conversation in browser memory (it clears on refresh/logout).
- **Saved insights viewer in the UI:** `document_insights` are saved in PostgreSQL on every summarise/extract/compare, and `GET /api/v1/insights` exists, but the frontend does not yet have a dedicated "Saved Insights" tab.
- **In-memory rate limiter:** The forgot-password rate limit resets if the server restarts (fine for a single free-tier Render instance; Redis would be needed for multi-instance scaling).
- **Render free-tier wake-up:** Free instances sleep after inactivity (~30–50 s cold start). The frontend mitigates this by sending a silent `/api/v1/health` wake-up ping when the welcome page opens and showing `"Server is waking up"` if sign-in takes > 3 seconds.
- **Local Windows DLL restriction:** On the development Windows laptop, Windows Application Control blocks `psycopg-binary`'s native DLL (so pure-Python `pg8000` or SQLite is used locally), whereas Render's Linux environment runs `psycopg` natively without issue.
- **Document renaming/moving UI:** Backend `PATCH /api/v1/folders/{id}` and `PATCH /api/v1/documents/{id}` exist, while the current React UI supports create/delete folders and upload-into-folder.
