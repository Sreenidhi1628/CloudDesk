# CloudDesk — Requirements Document (Phase 1)

## 1. Project Overview

**CloudDesk** is an agentic Retrieval-Augmented Generation (RAG) document management and knowledge discovery platform. It allows users to upload and organise **PDF** and **DOCX** files in folders, chat with their documents, generate summaries, extract structured key information, and compare multiple documents side by side.

**Core promise:** Every answer comes *only* from the user's uploaded documents and includes the **file name** and **page number** (for PDFs) or **section title** (for DOCX files). If the answer is not in the user's files, CloudDesk clearly says so instead of guessing.

---

## 2. Why These Scope Choices Were Made (Plain Language)

Since CloudDesk is built by **one final-year BSc Computer Science student**, the scope focuses on features that are genuinely impressive, demonstrable in a viva/presentation, and reliable to finish without burnout.

- **Only PDF and DOCX:** These cover almost all academic, business, and personal text documents. Adding scanned images, audio, Excel, or PowerPoint introduces extra failure modes and setup time.
- **Single-user data isolation first:** Each user only sees their own folders, files, and chats. Sharing and team workspaces add complex permission bugs that are not needed to prove agentic RAG.
- **Lightweight agentic workflow:** Instead of building a complicated multi-agent system, one clean router picks the right tool (search/Q&A, summarise, extract key info, or compare) based on what the user asks. This is easier to debug, test, and explain.

---

## 3. User Roles

| Role | Description | Permissions |
| :--- | :--- | :--- |
| **User** *(primary role)* | A registered student, researcher, or everyday user managing their own private library. | Register/log in, create/rename/delete folders, upload/move/download/delete their own PDF and DOCX files, chat with their documents, generate summaries, extract key info, compare documents, view saved insights. |
| **Admin** *(minimal stretch role)* | The project owner / demonstrator account. | Stored via the `role` column in the `users` table. For MVP, only used to access basic health/summary stats if time permits. A full admin dashboard is out of scope. |

---

## 4. Functional Requirements

### 4.1 Authentication & Account Management
- **FR-01:** Users can register with full name, email, and password.
- **FR-02:** Users can log in and receive a JWT access token for authenticated requests.
- **FR-03:** Users can view their own profile (`/auth/me`) and log out (client clears token).
- **FR-04:** Every protected endpoint enforces ownership—users cannot access another user's folders, documents, or chat history.

### 4.2 Folder & Document Management
- **FR-05:** Users can create, rename, and delete folders (including simple nested folders via a parent folder).
- **FR-06:** Users can upload PDF (`.pdf`) and Word (`.docx`) files up to a configurable limit (default **10 MB** per file) into a chosen folder or root level.
- **FR-07:** Original files are stored in **Cloudinary**; file metadata and processing status (`pending`, `processing`, `ready`, `failed`) are stored in **PostgreSQL**.
- **FR-08:** Users can list documents (filterable by folder, file type, or status), search by file name, move a document to another folder, download the original file, and delete a document (which also removes its vectors from ChromaDB and file from Cloudinary).
- **FR-09:** The UI displays processing status clearly so users know when a newly uploaded document is ready for Q&A.

### 4.3 Document Processing Pipeline (Ingestion)
- **FR-10:** On upload, the backend extracts text **page by page** from PDFs (recording `page_number`) and **section by section** from DOCX files (recording `section_title` from headings).
- **FR-11:** Text is split into overlapping chunks (approx. 800 characters with 120-character overlap) so sentences at chunk boundaries are not lost.
- **FR-12:** Each chunk is embedded into a vector and stored in **ChromaDB** along with metadata (`user_id`, `document_id`, `folder_id`, `file_name`, `file_type`, `page_number`, `section_title`, `chunk_index`).
- **FR-13:** If parsing or embedding fails, the document status becomes `failed` with a readable `error_message`.

### 4.4 Agentic RAG Chat & Grounded Q&A
- **FR-14:** Users can create, view, rename, and delete chat sessions.
- **FR-15:** In a chat message, users can optionally scope the question to specific **documents** or a **folder**; otherwise, CloudDesk searches across all of the user's `ready` documents.
- **FR-16:** The agentic router selects the appropriate tool for the user's intent:
  1. `search_documents` — standard grounded Q&A across retrieved chunks.
  2. `summarize_document` — summarises one selected document (or best-matching document).
  3. `extract_key_info` — extracts structured key facts (dates, people/organisations, amounts, deadlines, action items, key terms).
  4. `compare_documents` — compares two or more selected documents across key themes or user-specified criteria.
- **FR-17:** **Strict grounding rule:** The LLM is instructed to answer *only* from retrieved document chunks. If no sufficiently relevant chunks exist, CloudDesk responds: *"I could not find this information in your uploaded documents."* with `is_grounded: false` and empty citations.
- **FR-18:** Every grounded answer displays structured **citations** containing: `document_id`, `file_name`, `location` (e.g., `Page 4` or `Section: Payment Terms`), and a short text `snippet`.

### 4.5 Dedicated Knowledge Discovery Actions
- **FR-19 (Summarise):** Users can request a `brief` (bullet-point) or `detailed` summary of a single document from its detail view or chat.
- **FR-20 (Extract Key Info):** Users can extract key information from a document into structured fields (title/topic, key points, entities, dates/deadlines, numbers/amounts, action items), each backed by source citations.
- **FR-21 (Compare Documents):** Users can select **2 to 5 documents** and compare them on general themes or a custom question/focus (e.g., *"Compare payment terms and cancellation policies"*), producing similarities, differences, and a comparison table with citations.
- **FR-22 (Saved Insights):** Summaries, extractions, and comparisons are saved in PostgreSQL (`document_insights`) so users can revisit them without spending extra LLM API calls.

---

## 5. Non-Functional Requirements

| Area | Requirement |
| :--- | :--- |
| **Grounding & Accuracy** | Answers must never fabricate citations or invent facts outside retrieved chunks. Citations must map to real chunks stored in `document_chunks` / ChromaDB. |
| **Security** | Passwords hashed with `bcrypt`/`argon2`. Secrets kept in `.env` (never committed). File type and size validated before upload. All DB and ChromaDB queries filtered by authenticated `user_id`. |
| **Usability & Responsive UI** | Clean, accessible React interface that works smoothly on desktop and smaller screens (laptop/tablet/mobile), with clear loading states, empty states, and readable error messages. |
| **Performance** | File ingestion runs asynchronously via FastAPI `BackgroundTasks` so the upload endpoint responds quickly. Simple queries aim to return within a few seconds depending on the LLM API. |
| **Maintainability** | Clear modular architecture separating routes, services (parsing, chunking, embeddings, RAG/agent, LLM client), and database models. |
| **Cost Control** | Uses local persistent ChromaDB, free local embeddings (`sentence-transformers`) by default, and caches generated insights in PostgreSQL to minimise paid LLM API usage. |

---

## 6. Out of Scope (Phase 1 / MVP)

The following features are intentionally **excluded** to keep the project achievable for one student:

- **OCR for scanned PDFs / images** (text-based PDFs and DOCX only).
- **Other file formats** (XLSX, PPTX, TXT, CSV, audio, video, web scraping).
- **Real-time team collaboration**, shared folders, role-based access control beyond basic `user`/`admin`, or public share links.
- **OAuth / Social login** (Google/GitHub), email verification flows, and two-factor authentication (2FA).
- **In-browser document editing or annotation** (CloudDesk is for reading, organising, and querying).
- **Streaming voice chat / speech-to-text**.
- **Heavy task queues** (Celery, Redis, RabbitMQ) or microservices/Kubernetes deployment.
- **Custom fine-tuning of LLMs** (we use prompt engineering, tool routing, and RAG via an API).
- **Billing, subscriptions, or multi-tenant quotas**.
