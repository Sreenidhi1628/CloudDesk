const API_BASE = import.meta.env.VITE_API_BASE || "/api/v1";

async function parseError(response) {
  try {
    const data = await response.json();
    return data.detail || `Request failed (${response.status})`;
  } catch {
    return `Request failed (${response.status})`;
  }
}

export async function listFolders() {
  const res = await fetch(`${API_BASE}/folders`);
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

export async function createFolder(name, parent_id = null) {
  const res = await fetch(`${API_BASE}/folders`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ name, parent_id }),
  });
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

export async function deleteFolder(folderId) {
  const res = await fetch(`${API_BASE}/folders/${folderId}`, { method: "DELETE" });
  if (!res.ok) throw new Error(await parseError(res));
}

export async function listDocuments({ folderId = null, search = "", fileType = "" } = {}) {
  const params = new URLSearchParams();
  if (folderId) params.set("folder_id", folderId);
  if (search.trim()) params.set("search", search.trim());
  if (fileType) params.set("file_type", fileType);
  const query = params.toString() ? `?${params.toString()}` : "";
  const res = await fetch(`${API_BASE}/documents${query}`);
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

export async function uploadDocument(file, folderId = null) {
  const formData = new FormData();
  formData.append("file", file);
  const query = folderId && folderId !== "root" ? `?folder_id=${encodeURIComponent(folderId)}` : "";
  const res = await fetch(`${API_BASE}/documents/upload${query}`, {
    method: "POST",
    body: formData,
  });
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

export async function deleteDocument(documentId) {
  const res = await fetch(`${API_BASE}/documents/${documentId}`, { method: "DELETE" });
  if (!res.ok) throw new Error(await parseError(res));
}

export async function askAgent({ question, documentIds = null }) {
  const res = await fetch(`${API_BASE}/agent/chat`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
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
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ document_id: documentId, style }),
  });
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

export async function extractKeyInfoDoc(documentId, focus = "") {
  const res = await fetch(`${API_BASE}/ai/extract`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ document_id: documentId, focus: focus || null }),
  });
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

export async function compareDocs(documentIds, focus = "") {
  const res = await fetch(`${API_BASE}/ai/compare`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ document_ids: documentIds, focus: focus || null }),
  });
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}
