const API_BASE = import.meta.env.VITE_API_BASE || "/api/v1";
const TOKEN_KEY = "clouddesk_access_token";

export function getStoredToken() {
  return localStorage.getItem(TOKEN_KEY) || "";
}

export function setStoredToken(token) {
  if (token) localStorage.setItem(TOKEN_KEY, token);
  else localStorage.removeItem(TOKEN_KEY);
}

function authHeaders(extra = {}) {
  const token = getStoredToken();
  return token ? { Authorization: `Bearer ${token}`, ...extra } : { ...extra };
}

async function parseError(response) {
  try {
    const data = await response.json();
    return data.detail || `Request failed (${response.status})`;
  } catch {
    return `Request failed (${response.status})`;
  }
}

export function wakeServer() {
  // Fire-and-forget ping to wake Render's free instance while user reads the welcome page
  fetch(`${API_BASE}/health`, { method: "GET" }).catch(() => {});
}

export async function registerUser({ full_name, email, password }) {
  const res = await fetch(`${API_BASE}/auth/register`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ full_name, email, password }),
  });
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

export async function loginUser({ email, password }) {
  const res = await fetch(`${API_BASE}/auth/login`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ email, password }),
  });
  if (!res.ok) throw new Error(await parseError(res));
  const data = await res.json();
  setStoredToken(data.access_token);
  return data;
}

export async function googleSignIn({ id_token, password = null }) {
  const res = await fetch(`${API_BASE}/auth/google`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ id_token, password: password || null }),
  });
  const data = await res.json().catch(() => ({}));
  if (res.status === 409 && data.needs_password_link) {
    return { needsPasswordLink: true, email: data.email, detail: data.detail };
  }
  if (!res.ok) {
    throw new Error(data.detail || `Google sign-in failed (${res.status})`);
  }
  setStoredToken(data.access_token);
  return { needsPasswordLink: false, ...data };
}

export async function forgotPassword(email) {
  const res = await fetch(`${API_BASE}/auth/forgot-password`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ email }),
  });
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

export async function resetPassword({ token, new_password }) {
  const res = await fetch(`${API_BASE}/auth/reset-password`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ token, new_password }),
  });
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

export async function getMe() {
  const res = await fetch(`${API_BASE}/auth/me`, { headers: authHeaders() });
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

export function logoutUser() {
  setStoredToken("");
}

export async function listFolders() {
  const res = await fetch(`${API_BASE}/folders`, { headers: authHeaders() });
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

export async function createFolder(name, parent_id = null) {
  const res = await fetch(`${API_BASE}/folders`, {
    method: "POST",
    headers: authHeaders({ "Content-Type": "application/json" }),
    body: JSON.stringify({ name, parent_id }),
  });
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

export async function deleteFolder(folderId) {
  const res = await fetch(`${API_BASE}/folders/${folderId}`, {
    method: "DELETE",
    headers: authHeaders(),
  });
  if (!res.ok) throw new Error(await parseError(res));
}

export async function listDocuments({ folderId = null, search = "", fileType = "" } = {}) {
  const params = new URLSearchParams();
  if (folderId) params.set("folder_id", folderId);
  if (search.trim()) params.set("search", search.trim());
  if (fileType) params.set("file_type", fileType);
  const query = params.toString() ? `?${params.toString()}` : "";
  const res = await fetch(`${API_BASE}/documents${query}`, { headers: authHeaders() });
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

export async function uploadDocument(file, folderId = null) {
  const formData = new FormData();
  formData.append("file", file);
  const query = folderId && folderId !== "root" ? `?folder_id=${encodeURIComponent(folderId)}` : "";
  const res = await fetch(`${API_BASE}/documents/upload${query}`, {
    method: "POST",
    headers: authHeaders(),
    body: formData,
  });
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

export async function deleteDocument(documentId) {
  const res = await fetch(`${API_BASE}/documents/${documentId}`, {
    method: "DELETE",
    headers: authHeaders(),
  });
  if (!res.ok) throw new Error(await parseError(res));
}

export async function askAgent({ question, documentIds = null }) {
  const res = await fetch(`${API_BASE}/agent/chat`, {
    method: "POST",
    headers: authHeaders({ "Content-Type": "application/json" }),
    body: JSON.stringify({
      question,
      document_ids: documentIds && documentIds.length > 0 ? documentIds : null,
    }),
  });
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

export async function summarizeDoc(documentId, style = "brief") {
  const res = await fetch(`${API_BASE}/ai/summarize`, {
    method: "POST",
    headers: authHeaders({ "Content-Type": "application/json" }),
    body: JSON.stringify({ document_id: documentId, style }),
  });
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

export async function extractKeyInfoDoc(documentId, focus = "") {
  const res = await fetch(`${API_BASE}/ai/extract`, {
    method: "POST",
    headers: authHeaders({ "Content-Type": "application/json" }),
    body: JSON.stringify({ document_id: documentId, focus: focus || null }),
  });
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

export async function compareDocs(documentIds, focus = "") {
  const res = await fetch(`${API_BASE}/ai/compare`, {
    method: "POST",
    headers: authHeaders({ "Content-Type": "application/json" }),
    body: JSON.stringify({ document_ids: documentIds, focus: focus || null }),
  });
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}
