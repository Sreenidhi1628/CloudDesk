# CloudDesk — Database Design (Phase 1)

CloudDesk uses **PostgreSQL** for structured relational data (managed in Python via SQLAlchemy 2.0 + Alembic migrations). Document embeddings live in **ChromaDB**, linked back to PostgreSQL through `document_chunks.chroma_id`.

We keep the schema compact (**7 tables** total) so it is easy to understand, query, migrate, and defend in a final-year presentation.

---

## 1. Entity-Relationship Diagram

```mermaid
erDiagram
    users ||--o{ folders : owns
    users ||--o{ documents : owns
    users ||--o{ chat_sessions : starts
    users ||--o{ document_insights : generates
    folders ||--o{ folders : contains
    folders ||--o{ documents : organises
    documents ||--o{ document_chunks : split_into
    chat_sessions ||--o{ chat_messages : contains
    documents ||--o{ document_insights : analysed_in

    users {
        uuid id PK
        varchar email UK
        varchar password_hash
        varchar full_name
        varchar role
        timestamp created_at
        timestamp updated_at
    }

    folders {
        uuid id PK
        uuid user_id FK
        uuid parent_id FK
        varchar name
        timestamp created_at
        timestamp updated_at
    }

    documents {
        uuid id PK
        uuid user_id FK
        uuid folder_id FK
        varchar file_name
        varchar file_type
        integer file_size_bytes
        varchar cloudinary_public_id
        text cloudinary_url
        integer page_count
        integer section_count
        integer chunk_count
        varchar status
        text error_message
        timestamp created_at
        timestamp updated_at
    }

    document_chunks {
        uuid id PK
        uuid document_id FK
        varchar chroma_id UK
        integer chunk_index
        integer page_number
        varchar section_title
        text content_preview
        timestamp created_at
    }

    chat_sessions {
        uuid id PK
        uuid user_id FK
        varchar title
        timestamp created_at
        timestamp updated_at
    }

    chat_messages {
        uuid id PK
        uuid session_id FK
        varchar role
        text content
        varchar mode
        varchar tool_used
        boolean is_grounded
        jsonb citations
        timestamp created_at
    }

    document_insights {
        uuid id PK
        uuid user_id FK
        uuid document_id FK
        varchar insight_type
        jsonb source_document_ids
        jsonb result
        timestamp created_at
    }
```

---

## 2. Table Details

### 2.1 `users`
Stores user accounts and authentication credentials.

| Column | Type | Constraints | Purpose |
| :--- | :--- | :--- | :--- |
| `id` | `UUID` | `PRIMARY KEY` | Unique user ID (generated as UUIDv4). |
| `email` | `VARCHAR(255)` | `NOT NULL, UNIQUE` | Login email address. |
| `password_hash` | `VARCHAR(255)` | `NOT NULL` | Bcrypt/Argon2 hashed password (never plaintext). |
| `full_name` | `VARCHAR(120)` | `NOT NULL` | Display name shown in the UI. |
| `role` | `VARCHAR(20)` | `NOT NULL, DEFAULT 'user'` | `'user'` or `'admin'`. |
| `created_at` | `TIMESTAMPTZ` | `NOT NULL, DEFAULT NOW()` | Account creation time. |
| `updated_at` | `TIMESTAMPTZ` | `NOT NULL, DEFAULT NOW()` | Last update time. |

### 2.2 `folders`
Lets users organise documents into folders (including nested subfolders).

| Column | Type | Constraints | Purpose |
| :--- | :--- | :--- | :--- |
| `id` | `UUID` | `PRIMARY KEY` | Unique folder ID. |
| `user_id` | `UUID` | `NOT NULL, FK → users.id (CASCADE)` | Folder owner. |
| `parent_id` | `UUID` | `NULL, FK → folders.id (CASCADE)` | `NULL` for top-level folders; points to parent folder when nested. |
| `name` | `VARCHAR(120)` | `NOT NULL` | Folder name (unique per `user_id` + `parent_id`). |
| `created_at` | `TIMESTAMPTZ` | `NOT NULL, DEFAULT NOW()` | Creation time. |
| `updated_at` | `TIMESTAMPTZ` | `NOT NULL, DEFAULT NOW()` | Last rename/move time. |

> **Plain-language note:** Using a self-referencing `parent_id` gives us nested folders with just one table. If a user deletes a folder, cascading deletes simplify cleanup (we will warn the user in the UI and also remove the corresponding files from Cloudinary and ChromaDB).

### 2.3 `documents`
Stores metadata for every uploaded PDF or DOCX file and tracks background processing status.

| Column | Type | Constraints | Purpose |
| :--- | :--- | :--- | :--- |
| `id` | `UUID` | `PRIMARY KEY` | Unique document ID. |
| `user_id` | `UUID` | `NOT NULL, FK → users.id (CASCADE)` | Document owner. |
| `folder_id` | `UUID` | `NULL, FK → folders.id (SET NULL)` | Optional folder (`NULL` means root / Unfiled). |
| `file_name` | `VARCHAR(255)` | `NOT NULL` | Original file name shown in UI and citations. |
| `file_type` | `VARCHAR(10)` | `NOT NULL` | `'pdf'` or `'docx'`. |
| `file_size_bytes` | `INTEGER` | `NOT NULL` | File size in bytes. |
| `cloudinary_public_id` | `VARCHAR(255)` | `NOT NULL` | Used to delete or generate signed URLs in Cloudinary. |
| `cloudinary_url` | `TEXT` | `NOT NULL` | Cloudinary secure URL for downloading the file. |
| `page_count` | `INTEGER` | `NULL` | Total pages (populated for PDFs). |
| `section_count` | `INTEGER` | `NULL` | Total detected sections (populated for DOCX). |
| `chunk_count` | `INTEGER` | `NOT NULL, DEFAULT 0` | Number of chunks indexed in ChromaDB. |
| `status` | `VARCHAR(20)` | `NOT NULL, DEFAULT 'pending'` | `'pending'`, `'processing'`, `'ready'`, or `'failed'`. |
| `error_message` | `TEXT` | `NULL` | Friendly error reason if `status = 'failed'`. |
| `created_at` | `TIMESTAMPTZ` | `NOT NULL, DEFAULT NOW()` | Upload timestamp. |
| `updated_at` | `TIMESTAMPTZ` | `NOT NULL, DEFAULT NOW()` | Last metadata or status update. |

### 2.4 `document_chunks`
A lightweight mirror of the chunks stored in ChromaDB so we can inspect, debug, and verify citations directly from PostgreSQL.

| Column | Type | Constraints | Purpose |
| :--- | :--- | :--- | :--- |
| `id` | `UUID` | `PRIMARY KEY` | Unique chunk record ID. |
| `document_id` | `UUID` | `NOT NULL, FK → documents.id (CASCADE)` | Parent document. |
| `chroma_id` | `VARCHAR(120)` | `NOT NULL, UNIQUE` | Matching vector ID stored inside ChromaDB. |
| `chunk_index` | `INTEGER` | `NOT NULL` | Order of the chunk within the document (`0, 1, 2, ...`). |
| `page_number` | `INTEGER` | `NULL` | 1-based page number (for PDFs). |
| `section_title` | `VARCHAR(255)` | `NULL` | Heading/section name (for DOCX). |
| `content_preview` | `TEXT` | `NOT NULL` | Chunk text (or snippet) used for citation previews and summaries. |
| `created_at` | `TIMESTAMPTZ` | `NOT NULL, DEFAULT NOW()` | Indexing timestamp. |

### 2.5 `chat_sessions`
Groups related chat messages into conversations.

| Column | Type | Constraints | Purpose |
| :--- | :--- | :--- | :--- |
| `id` | `UUID` | `PRIMARY KEY` | Unique session ID. |
| `user_id` | `UUID` | `NOT NULL, FK → users.id (CASCADE)` | Session owner. |
| `title` | `VARCHAR(160)` | `NOT NULL, DEFAULT 'New Chat'` | Short title (auto-updated from first question if desired). |
| `created_at` | `TIMESTAMPTZ` | `NOT NULL, DEFAULT NOW()` | Creation time. |
| `updated_at` | `TIMESTAMPTZ` | `NOT NULL, DEFAULT NOW()` | Last message time (for sorting sidebar). |

### 2.6 `chat_messages`
Stores every user question and assistant answer, including the citations shown in the UI.

| Column | Type | Constraints | Purpose |
| :--- | :--- | :--- | :--- |
| `id` | `UUID` | `PRIMARY KEY` | Unique message ID. |
| `session_id` | `UUID` | `NOT NULL, FK → chat_sessions.id (CASCADE)` | Parent chat session. |
| `role` | `VARCHAR(20)` | `NOT NULL` | `'user'` or `'assistant'`. |
| `content` | `TEXT` | `NOT NULL` | Message text / markdown answer. |
| `mode` | `VARCHAR(20)` | `NULL` | Optional requested mode (`'qa'`, `'summary'`, `'extract'`, `'compare'`). |
| `tool_used` | `VARCHAR(40)` | `NULL` | Tool chosen by the agent (`search_documents`, `summarize_document`, `extract_key_info`, `compare_documents`). |
| `is_grounded` | `BOOLEAN` | `NULL` | `true` if backed by retrieved chunks, `false` if refused as not found. |
| `citations` | `JSONB` | `NULL` | Array of `{ document_id, file_name, location, snippet }`. |
| `created_at` | `TIMESTAMPTZ` | `NOT NULL, DEFAULT NOW()` | Message timestamp. |

> **Plain-language note:** Using `JSONB` for `citations` avoids creating an extra join table just to store small source badges attached to a chat message. PostgreSQL handles `JSONB` natively and fast.

### 2.7 `document_insights`
Caches generated summaries, key-info extractions, and document comparisons.

| Column | Type | Constraints | Purpose |
| :--- | :--- | :--- | :--- |
| `id` | `UUID` | `PRIMARY KEY` | Unique insight ID. |
| `user_id` | `UUID` | `NOT NULL, FK → users.id (CASCADE)` | Insight owner. |
| `document_id` | `UUID` | `NULL, FK → documents.id (CASCADE)` | Primary document for `summary` or `key_info`; `NULL` for multi-doc `comparison`. |
| `insight_type` | `VARCHAR(20)` | `NOT NULL` | `'summary'`, `'key_info'`, or `'comparison'`. |
| `source_document_ids` | `JSONB` | `NOT NULL` | List of UUID strings of all documents used. |
| `result` | `JSONB` | `NOT NULL` | Structured output + citations from the LLM. |
| `created_at` | `TIMESTAMPTZ` | `NOT NULL, DEFAULT NOW()` | Generation timestamp. |

---

## 3. Recommended Indexes

- `folders(user_id, parent_id)` — fast folder tree lookups.
- `documents(user_id, folder_id)` — fast document listing per folder.
- `documents(user_id, status)` — quickly filter `ready` documents.
- `document_chunks(document_id, chunk_index)` — fast ordered retrieval for summaries.
- `chat_sessions(user_id, updated_at DESC)` — sort recent conversations in sidebar.
- `chat_messages(session_id, created_at ASC)` — load chat messages in chronological order.
- `document_insights(user_id, insight_type, created_at DESC)` — load saved summaries/comparisons quickly.

---

## 4. ChromaDB Collection Design (For Reference)

We store all vectors in a single persistent ChromaDB collection named `clouddesk_chunks`.

- **ID:** matches `document_chunks.chroma_id` (e.g., `{document_id}_{chunk_index}`)
- **Document:** chunk text
- **Embedding:** 384-dimensional vector from `all-MiniLM-L6-v2`
- **Metadata:**
  ```json
  {
    "user_id": "uuid",
    "document_id": "uuid",
    "folder_id": "uuid-or-root",
    "file_name": "project_proposal.pdf",
    "file_type": "pdf",
    "page_number": 3,
    "section_title": "",
    "chunk_index": 5
  }
  ```

> **Plain-language note:** Using **one** collection with `user_id` metadata filtering is simpler and uses less memory than creating a separate collection for every user or every document.
