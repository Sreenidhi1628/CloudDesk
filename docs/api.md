# CloudDesk — API Specification (Phase 1)

**Base URL:** `/api/v1`  
**Auth:** Bearer JWT token in the `Authorization` header (`Authorization: Bearer <access_token>`) for all endpoints except `/health`, `/auth/register`, and `/auth/login`.  
**Content Type:** `application/json` (except file upload, which uses `multipart/form-data`).

---

## 1. Standard Error Format

All error responses use a consistent structure so the React frontend can display clear messages:

```json
{
  "detail": "Document not found or you do not have access."
}
```

Common status codes:
- `200 OK` — request succeeded
- `201 Created` — resource created
- `202 Accepted` — file uploaded and queued for background processing
- `204 No Content` — resource deleted
- `400 Bad Request` — invalid file type, file too large, or invalid input
- `401 Unauthorized` — missing/invalid JWT token
- `404 Not Found` — resource does not exist (or belongs to another user)
- `500 Internal Server Error` — unexpected server error

---

## 2. Health Check

### `GET /api/v1/health`
Checks whether the API and PostgreSQL connection are running.

**Response (`200 OK`):**
```json
{
  "status": "ok",
  "database": "connected",
  "chromadb": "ready"
}
```

---

## 3. Authentication

### `POST /api/v1/auth/register`
Creates a new user account.

**Request:**
```json
{
  "full_name": "Aarav Sharma",
  "email": "aarav@example.com",
  "password": "StrongPassword123!"
}
```

**Response (`201 Created`):**
```json
{
  "id": "8f3c2a10-5b4d-4f61-9a1b-1234567890ab",
  "full_name": "Aarav Sharma",
  "email": "aarav@example.com",
  "role": "user",
  "created_at": "2026-12-24T07:30:00Z"
}
```

### `POST /api/v1/auth/login`
Authenticates a user and returns a JWT access token.

**Request:**
```json
{
  "email": "aarav@example.com",
  "password": "StrongPassword123!"
}
```

**Response (`200 OK`):**
```json
{
  "access_token": "eyJhbGciOiJIUzI1NiIs...",
  "token_type": "bearer",
  "user": {
    "id": "8f3c2a10-5b4d-4f61-9a1b-1234567890ab",
    "full_name": "Aarav Sharma",
    "email": "aarav@example.com",
    "role": "user"
  }
}
```

### `GET /api/v1/auth/me`
Returns the currently authenticated user's profile.

**Response (`200 OK`):**
```json
{
  "id": "8f3c2a10-5b4d-4f61-9a1b-1234567890ab",
  "full_name": "Aarav Sharma",
  "email": "aarav@example.com",
  "role": "user",
  "created_at": "2026-12-24T07:30:00Z"
}
```

---

## 4. Folders

### `GET /api/v1/folders`
Lists all folders belonging to the current user (flat list with `parent_id` so React can render a tree).

**Response (`200 OK`):**
```json
[
  {
    "id": "11111111-1111-1111-1111-111111111111",
    "name": "Semester 6",
    "parent_id": null,
    "document_count": 3,
    "created_at": "2026-12-24T07:40:00Z"
  },
  {
    "id": "22222222-2222-2222-2222-222222222222",
    "name": "Research Papers",
    "parent_id": "11111111-1111-1111-1111-111111111111",
    "document_count": 2,
    "created_at": "2026-12-24T07:42:00Z"
  }
]
```

### `POST /api/v1/folders`
Creates a new folder.

**Request:**
```json
{
  "name": "Contracts",
  "parent_id": null
}
```

**Response (`201 Created`):** returns the created folder object.

### `PATCH /api/v1/folders/{folder_id}`
Renames or moves a folder.

**Request:**
```json
{
  "name": "Legal Contracts",
  "parent_id": null
}
```

**Response (`200 OK`):** returns the updated folder object.

### `DELETE /api/v1/folders/{folder_id}`
Deletes a folder and removes its subfolders and associated documents (including Cloudinary files and ChromaDB vectors).

**Response:** `204 No Content`

---

## 5. Documents

### `POST /api/v1/documents/upload`
Uploads a `.pdf` or `.docx` file to Cloudinary, creates the database record with `status: "pending"`, and queues background parsing/embedding.

**Request (`multipart/form-data`):**
- `file`: binary PDF or DOCX file (max 10 MB)
- `folder_id`: *(optional)* UUID string

**Response (`202 Accepted`):**
```json
{
  "id": "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee",
  "file_name": "project_proposal.pdf",
  "file_type": "pdf",
  "file_size_bytes": 482190,
  "folder_id": "11111111-1111-1111-1111-111111111111",
  "status": "pending",
  "page_count": null,
  "section_count": null,
  "chunk_count": 0,
  "cloudinary_url": "https://res.cloudinary.com/.../project_proposal.pdf",
  "created_at": "2026-12-24T08:00:00Z"
}
```

### `GET /api/v1/documents`
Lists documents for the current user.

**Query params (all optional):**
- `folder_id` (UUID, or `root` for unfiled documents)
- `file_type` (`pdf` or `docx`)
- `status` (`pending`, `processing`, `ready`, `failed`)
- `search` (case-insensitive substring match on `file_name`)

**Response (`200 OK`):**
```json
[
  {
    "id": "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee",
    "file_name": "project_proposal.pdf",
    "file_type": "pdf",
    "file_size_bytes": 482190,
    "folder_id": "11111111-1111-1111-1111-111111111111",
    "status": "ready",
    "page_count": 12,
    "section_count": null,
    "chunk_count": 34,
    "error_message": null,
    "created_at": "2026-12-24T08:00:00Z",
    "updated_at": "2026-12-24T08:00:14Z"
  }
]
```

### `GET /api/v1/documents/{document_id}`
Gets full metadata for one document (also used by the frontend to poll until `status` is `ready` or `failed`).

**Response (`200 OK`):** same shape as a document item above, plus `cloudinary_url`.

### `PATCH /api/v1/documents/{document_id}`
Renames or moves a document to another folder (`folder_id: null` moves to root).

**Request:**
```json
{
  "file_name": "final_project_proposal.pdf",
  "folder_id": "22222222-2222-2222-2222-222222222222"
}
```

**Response (`200 OK`):** returns the updated document object.

### `GET /api/v1/documents/{document_id}/download`
Returns a download URL (or redirects to Cloudinary) for the original file.

**Response (`200 OK`):**
```json
{
  "file_name": "project_proposal.pdf",
  "download_url": "https://res.cloudinary.com/.../project_proposal.pdf"
}
```

### `DELETE /api/v1/documents/{document_id}`
Deletes the document from PostgreSQL (cascades to `document_chunks`), removes vectors from ChromaDB, and deletes the file from Cloudinary.

**Response:** `204 No Content`

---

## 6. Agentic Chat

### `POST /api/v1/chat/sessions`
Creates a new chat session.

**Request:**
```json
{
  "title": "Project Proposal Q&A"
}
```

**Response (`201 Created`):**
```json
{
  "id": "99999999-8888-7777-6666-555555555555",
  "title": "Project Proposal Q&A",
  "created_at": "2026-12-24T08:10:00Z",
  "updated_at": "2026-12-24T08:10:00Z"
}
```

### `GET /api/v1/chat/sessions`
Lists all chat sessions for the current user, ordered by `updated_at DESC`.

### `GET /api/v1/chat/sessions/{session_id}/messages`
Returns all messages in chronological order for a chat session.

### `POST /api/v1/chat/sessions/{session_id}/messages`
Main **agentic RAG endpoint**. Accepts a question and optional scope (`folder_id` or `document_ids`). Routes to the appropriate tool and returns a strictly grounded answer with citations.

**Request:**
```json
{
  "content": "What is the submission deadline mentioned in the proposal?",
  "folder_id": null,
  "document_ids": ["aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"]
}
```

**Response (`200 OK` — Grounded Answer):**
```json
{
  "id": "c1c1c1c1-2222-3333-4444-555555555555",
  "session_id": "99999999-8888-7777-6666-555555555555",
  "role": "assistant",
  "tool_used": "search_documents",
  "is_grounded": true,
  "content": "The final report submission deadline is 15 March 2027, followed by the viva presentation in the first week of April 2027.",
  "citations": [
    {
      "document_id": "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee",
      "file_name": "project_proposal.pdf",
      "location": "Page 4",
      "snippet": "Final report submission is scheduled for 15 March 2027. Viva presentations will take place during the first week of April 2027."
    }
  ],
  "created_at": "2026-12-24T08:11:05Z"
}
```

**Response (`200 OK` — Not Found in Documents):**
```json
{
  "id": "d2d2d2d2-2222-3333-4444-555555555555",
  "session_id": "99999999-8888-7777-6666-555555555555",
  "role": "assistant",
  "tool_used": "search_documents",
  "is_grounded": false,
  "content": "I could not find this information in your uploaded documents.",
  "citations": [],
  "created_at": "2026-12-24T08:12:00Z"
}
```

### `DELETE /api/v1/chat/sessions/{session_id}`
Deletes a chat session and all its messages.

**Response:** `204 No Content`

---

## 7. Knowledge Discovery Actions (Direct Tools & Saved Insights)

These endpoints power the dedicated **Summarise**, **Extract Key Info**, and **Compare** buttons in the UI, and save results to `document_insights`.

### `POST /api/v1/ai/summarize`
Generates a `brief` or `detailed` summary for one `ready` document.

**Request:**
```json
{
  "document_id": "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee",
  "style": "brief"
}
```

**Response (`200 OK`):**
```json
{
  "insight_id": "77777777-aaaa-bbbb-cccc-000000000001",
  "insight_type": "summary",
  "document_id": "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee",
  "file_name": "project_proposal.pdf",
  "style": "brief",
  "summary": "This proposal outlines CloudDesk, an agentic RAG platform for managing PDF and DOCX files with cited Q&A, summaries, extraction, and document comparison.",
  "key_points": [
    "Stores files in Cloudinary and metadata in PostgreSQL.",
    "Indexes chunks with page/section tags in ChromaDB."
  ],
  "citations": [
    {
      "document_id": "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee",
      "file_name": "project_proposal.pdf",
      "location": "Page 1",
      "snippet": "CloudDesk enables users to upload PDF and DOCX documents..."
    }
  ]
}
```

### `POST /api/v1/ai/extract`
Extracts structured key information from one `ready` document.

**Request:**
```json
{
  "document_id": "bbbbbbbb-cccc-dddd-eeee-ffffffffffff",
  "focus": "dates, amounts, action items"
}
```

**Response (`200 OK`):**
```json
{
  "insight_id": "77777777-aaaa-bbbb-cccc-000000000002",
  "insight_type": "key_info",
  "document_id": "bbbbbbbb-cccc-dddd-eeee-ffffffffffff",
  "file_name": "service_agreement.docx",
  "items": [
    {
      "category": "Date / Deadline",
      "value": "30-day cancellation notice required",
      "location": "Section: Termination",
      "snippet": "Either party may terminate with 30 days' written notice."
    },
    {
      "category": "Amount",
      "value": "$1,200 monthly retainer",
      "location": "Section: Payment Terms",
      "snippet": "Client agrees to pay a monthly retainer of $1,200."
    }
  ]
}
```

### `POST /api/v1/ai/compare`
Compares **2 to 5** `ready` documents on general themes or a specific question/focus.

**Request:**
```json
{
  "document_ids": [
    "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee",
    "bbbbbbbb-cccc-dddd-eeee-ffffffffffff"
  ],
  "focus": "payment terms and cancellation policy"
}
```

**Response (`200 OK`):**
```json
{
  "insight_id": "77777777-aaaa-bbbb-cccc-000000000003",
  "insight_type": "comparison",
  "source_document_ids": [
    "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee",
    "bbbbbbbb-cccc-dddd-eeee-ffffffffffff"
  ],
  "summary": "Both documents require written notice to cancel, but they differ in billing cycle and refund eligibility.",
  "similarities": [
    "Both require written notice prior to termination."
  ],
  "differences": [
    {
      "aspect": "Cancellation Notice",
      "details": [
        {
          "file_name": "vendor_a.pdf",
          "value": "14 days' notice",
          "location": "Page 3"
        },
        {
          "file_name": "vendor_b.docx",
          "value": "30 days' notice",
          "location": "Section: Termination"
        }
      ]
    }
  ],
  "citations": [
    {
      "document_id": "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee",
      "file_name": "vendor_a.pdf",
      "location": "Page 3",
      "snippet": "Cancellation requires 14 days' written notice."
    },
    {
      "document_id": "bbbbbbbb-cccc-dddd-eeee-ffffffffffff",
      "file_name": "vendor_b.docx",
      "location": "Section: Termination",
      "snippet": "Either party may terminate with 30 days' written notice."
    }
  ]
}
```

### `GET /api/v1/insights`
Lists saved summaries, extractions, and comparisons for the current user.

**Query params (optional):**
- `insight_type` (`summary`, `key_info`, `comparison`)
- `document_id` (UUID)

**Response (`200 OK`):** array of saved `document_insights` objects.
