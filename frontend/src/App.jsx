import { useCallback, useEffect, useRef, useState } from "react";
import {
  FileText,
  Folder,
  FolderPlus,
  GitCompare,
  Layers,
  ListChecks,
  LogOut,
  Search,
  Send,
  Sparkles,
  Trash2,
  Upload,
} from "lucide-react";
import {
  askAgent,
  compareDocs,
  createFolder,
  deleteDocument,
  deleteFolder,
  extractKeyInfoDoc,
  getMe,
  getStoredToken,
  listDocuments,
  listFolders,
  loginUser,
  logoutUser,
  registerUser,
  summarizeDoc,
  uploadDocument,
} from "./api";

function formatBytes(bytes) {
  if (!bytes) return "0 B";
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

export default function App() {
  const [user, setUser] = useState(null);
  const [authChecking, setAuthChecking] = useState(true);
  const [authMode, setAuthMode] = useState("login"); // 'login' | 'register'
  const [authForm, setAuthForm] = useState({ full_name: "", email: "", password: "" });
  const [authError, setAuthError] = useState("");
  const [authSubmitting, setAuthSubmitting] = useState(false);

  const [folders, setFolders] = useState([]);
  const [activeFolder, setActiveFolder] = useState("all"); // 'all' | 'root' | folderId
  const [newFolderName, setNewFolderName] = useState("");

  const [documents, setDocuments] = useState([]);
  const [search, setSearch] = useState("");
  const [selectedIds, setSelectedIds] = useState([]);
  const [uploading, setUploading] = useState(false);

  const [messages, setMessages] = useState([]);
  const [question, setQuestion] = useState("");
  const [busy, setBusy] = useState(false);
  const [openTraceIdx, setOpenTraceIdx] = useState({});
  const [error, setError] = useState("");

  const fileInputRef = useRef(null);
  const messagesEndRef = useRef(null);

  useEffect(() => {
    if (!getStoredToken()) {
      setAuthChecking(false);
      return;
    }
    getMe()
      .then((profile) => setUser(profile))
      .catch(() => logoutUser())
      .finally(() => setAuthChecking(false));
  }, []);

  const refreshFolders = useCallback(async () => {
    const data = await listFolders();
    setFolders(data);
  }, []);

  const refreshDocuments = useCallback(async () => {
    const folderId = activeFolder === "all" ? null : activeFolder;
    const data = await listDocuments({ folderId, search });
    setDocuments(data);
  }, [activeFolder, search]);

  useEffect(() => {
    if (!user) return;
    Promise.all([refreshFolders(), refreshDocuments()]).catch((err) =>
      setError(err.message)
    );
  }, [user, refreshFolders, refreshDocuments]);

  async function handleAuthSubmit(e) {
    e.preventDefault();
    setAuthError("");
    setAuthSubmitting(true);
    try {
      if (authMode === "register") {
        await registerUser(authForm);
      }
      const res = await loginUser({ email: authForm.email, password: authForm.password });
      setUser(res.user);
      setMessages([]);
      setSelectedIds([]);
      setActiveFolder("all");
      setAuthForm({ full_name: "", email: "", password: "" });
    } catch (err) {
      setAuthError(err.message);
    } finally {
      setAuthSubmitting(false);
    }
  }

  function handleLogout() {
    logoutUser();
    setUser(null);
    setFolders([]);
    setDocuments([]);
    setMessages([]);
    setSelectedIds([]);
    setError("");
  }

  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, busy]);

  async function handleCreateFolder(e) {
    e.preventDefault();
    const trimmed = newFolderName.trim();
    if (!trimmed) return;
    setError("");
    try {
      await createFolder(trimmed);
      setNewFolderName("");
      await refreshFolders();
    } catch (err) {
      setError(err.message);
    }
  }

  async function handleDeleteFolder(e, folderId) {
    e.stopPropagation();
    setError("");
    try {
      await deleteFolder(folderId);
      if (activeFolder === folderId) setActiveFolder("all");
      await Promise.all([refreshFolders(), refreshDocuments()]);
    } catch (err) {
      setError(err.message);
    }
  }

  async function handleUploadChange(e) {
    const file = e.target.files?.[0];
    if (!file) return;
    setError("");
    setUploading(true);
    try {
      const targetFolder = activeFolder === "all" || activeFolder === "root" ? null : activeFolder;
      await uploadDocument(file, targetFolder);
      await Promise.all([refreshFolders(), refreshDocuments()]);
    } catch (err) {
      setError(err.message);
    } finally {
      setUploading(false);
      e.target.value = "";
    }
  }

  async function handleDeleteDoc(docId) {
    setError("");
    try {
      await deleteDocument(docId);
      setSelectedIds((prev) => prev.filter((id) => id !== docId));
      await Promise.all([refreshFolders(), refreshDocuments()]);
    } catch (err) {
      setError(err.message);
    }
  }

  function toggleSelect(docId) {
    setSelectedIds((prev) =>
      prev.includes(docId) ? prev.filter((id) => id !== docId) : [...prev, docId]
    );
  }

  async function handleAsk(e) {
    e.preventDefault();
    const prompt = question.trim();
    if (!prompt || busy) return;
    setError("");
    setQuestion("");
    setMessages((prev) => [...prev, { role: "user", content: prompt }]);
    setBusy(true);
    try {
      const res = await askAgent({ question: prompt, documentIds: selectedIds });
      setMessages((prev) => [
        ...prev,
        {
          role: "assistant",
          content: res.content,
          tool_used: res.tool_used,
          is_grounded: res.is_grounded,
          citations: res.citations || [],
          key_points: res.key_points || [],
          steps: res.steps || [],
          retries_used: res.retries_used || 0,
        },
      ]);
    } catch (err) {
      setError(err.message);
    } finally {
      setBusy(false);
    }
  }

  async function handleSummarize(doc) {
    setError("");
    setMessages((prev) => [...prev, { role: "user", content: `Summarise “${doc.file_name}”` }]);
    setBusy(true);
    try {
      const res = await summarizeDoc(doc.id, "brief");
      setMessages((prev) => [
        ...prev,
        {
          role: "assistant",
          content: res.summary,
          tool_used: "summarize_document",
          is_grounded: res.is_grounded,
          key_points: res.key_points || [],
          citations: res.citations || [],
        },
      ]);
    } catch (err) {
      setError(err.message);
    } finally {
      setBusy(false);
    }
  }

  async function handleExtract(doc) {
    setError("");
    setMessages((prev) => [
      ...prev,
      { role: "user", content: `Extract key information from “${doc.file_name}”` },
    ]);
    setBusy(true);
    try {
      const res = await extractKeyInfoDoc(doc.id);
      const summary =
        res.items && res.items.length > 0
          ? `Extracted ${res.items.length} key items from ${res.file_name}.`
          : "No key items were found in this document.";
      setMessages((prev) => [
        ...prev,
        {
          role: "assistant",
          content: summary,
          tool_used: "extract_key_info",
          is_grounded: res.is_grounded,
          items: res.items || [],
          citations: res.citations || [],
        },
      ]);
    } catch (err) {
      setError(err.message);
    } finally {
      setBusy(false);
    }
  }

  async function handleCompare() {
    if (selectedIds.length < 2) return;
    setError("");
    setMessages((prev) => [
      ...prev,
      { role: "user", content: `Compare ${selectedIds.length} selected documents` },
    ]);
    setBusy(true);
    try {
      const res = await compareDocs(selectedIds.slice(0, 5));
      setMessages((prev) => [
        ...prev,
        {
          role: "assistant",
          content: res.summary,
          tool_used: "compare_documents",
          is_grounded: res.is_grounded,
          similarities: res.similarities || [],
          differences: res.differences || [],
          citations: res.citations || [],
        },
      ]);
    } catch (err) {
      setError(err.message);
    } finally {
      setBusy(false);
    }
  }

  if (authChecking) {
    return (
      <div className="auth-screen">
        <span style={{ color: "var(--ink-muted)", fontSize: 14 }}>Loading CloudDesk…</span>
      </div>
    );
  }

  if (!user) {
    return (
      <div className="auth-screen">
        <div className="auth-card">
          <div className="brand">
            <div className="brand-mark">C</div>
            <span className="brand-name">CloudDesk</span>
          </div>
          <h1>{authMode === "login" ? "Sign in to your workspace" : "Create your account"}</h1>
          <p className="auth-sub">
            Your documents, folders, and chat history stay private to your account.
          </p>

          {authError && (
            <div className="banner-error" style={{ margin: 0 }} role="alert">
              <span>{authError}</span>
            </div>
          )}

          <form className="auth-form" onSubmit={handleAuthSubmit}>
            {authMode === "register" && (
              <div className="auth-field">
                <label htmlFor="full-name">Full name</label>
                <input
                  id="full-name"
                  type="text"
                  required
                  value={authForm.full_name}
                  onChange={(e) => setAuthForm((f) => ({ ...f, full_name: e.target.value }))}
                  placeholder="Aarav Sharma"
                />
              </div>
            )}
            <div className="auth-field">
              <label htmlFor="email">Email</label>
              <input
                id="email"
                type="email"
                required
                value={authForm.email}
                onChange={(e) => setAuthForm((f) => ({ ...f, email: e.target.value }))}
                placeholder="you@example.com"
              />
            </div>
            <div className="auth-field">
              <label htmlFor="password">Password</label>
              <input
                id="password"
                type="password"
                required
                minLength={6}
                value={authForm.password}
                onChange={(e) => setAuthForm((f) => ({ ...f, password: e.target.value }))}
                placeholder="At least 6 characters"
              />
            </div>
            <button className="btn-primary" type="submit" disabled={authSubmitting}>
              {authSubmitting
                ? "Please wait…"
                : authMode === "login"
                ? "Sign in"
                : "Create account"}
            </button>
          </form>

          <div className="auth-switch">
            {authMode === "login" ? (
              <>
                New to CloudDesk?{" "}
                <button
                  type="button"
                  onClick={() => {
                    setAuthMode("register");
                    setAuthError("");
                  }}
                >
                  Create an account
                </button>
              </>
            ) : (
              <>
                Already have an account?{" "}
                <button
                  type="button"
                  onClick={() => {
                    setAuthMode("login");
                    setAuthError("");
                  }}
                >
                  Sign in
                </button>
              </>
            )}
          </div>
        </div>
      </div>
    );
  }

  return (
    <div className="app-shell">
      {/* Sidebar: Folders */}
      <aside className="sidebar">
        <div className="brand">
          <div className="brand-mark">C</div>
          <span className="brand-name">CloudDesk</span>
        </div>

        <div>
          <div className="sidebar-section-label">Library</div>
          <div className="folder-list">
            <button
              className={`folder-item ${activeFolder === "all" ? "active" : ""}`}
              onClick={() => setActiveFolder("all")}
            >
              <span className="folder-item-left">
                <Layers size={15} />
                <span>All Documents</span>
              </span>
            </button>
            <button
              className={`folder-item ${activeFolder === "root" ? "active" : ""}`}
              onClick={() => setActiveFolder("root")}
            >
              <span className="folder-item-left">
                <Folder size={15} />
                <span>Unfiled</span>
              </span>
            </button>
          </div>
        </div>

        <div>
          <div className="sidebar-section-label">Folders</div>
          <div className="folder-list">
            {folders.map((folder) => (
              <div
                key={folder.id}
                role="button"
                tabIndex={0}
                className={`folder-item ${activeFolder === folder.id ? "active" : ""}`}
                onClick={() => setActiveFolder(folder.id)}
                onKeyDown={(e) => {
                  if (e.key === "Enter" || e.key === " ") setActiveFolder(folder.id);
                }}
              >
                <span className="folder-item-left">
                  <Folder size={15} />
                  <span>{folder.name}</span>
                </span>
                <span style={{ display: "flex", alignItems: "center", gap: 4 }}>
                  <span className="folder-count">{folder.document_count}</span>
                  <button
                    className="btn-danger-icon"
                    aria-label={`Delete folder ${folder.name}`}
                    onClick={(e) => handleDeleteFolder(e, folder.id)}
                  >
                    <Trash2 size={13} />
                  </button>
                </span>
              </div>
            ))}
          </div>

          <form className="folder-create-form" onSubmit={handleCreateFolder}>
            <input
              type="text"
              placeholder="New folder…"
              value={newFolderName}
              onChange={(e) => setNewFolderName(e.target.value)}
            />
            <button className="btn-ghost" type="submit" aria-label="Create folder">
              <FolderPlus size={15} />
            </button>
          </form>
        </div>

        <div className="sidebar-footer">
          <span className="user-label" title={user.email}>
            {user.full_name}
          </span>
          <button
            className="btn-ghost"
            onClick={handleLogout}
            aria-label="Sign out"
            title="Sign out"
          >
            <LogOut size={13} />
          </button>
        </div>
      </aside>

      {/* Middle pane: Documents */}
      <section className="docs-pane">
        <div className="pane-header">
          <h1 className="pane-title">Documents</h1>
          <input
            ref={fileInputRef}
            type="file"
            accept=".pdf,.docx"
            hidden
            onChange={handleUploadChange}
          />
          <button
            className="btn-primary"
            disabled={uploading}
            onClick={() => fileInputRef.current?.click()}
          >
            <Upload size={14} />
            {uploading ? "Uploading…" : "Upload"}
          </button>
        </div>

        <div className="docs-toolbar">
          <div className="search-box">
            <Search size={14} />
            <input
              type="text"
              placeholder="Filter by file name…"
              value={search}
              onChange={(e) => setSearch(e.target.value)}
            />
          </div>
          {selectedIds.length >= 2 && (
            <button className="btn-ghost" disabled={busy} onClick={handleCompare}>
              <GitCompare size={14} />
              Compare {selectedIds.length} selected
            </button>
          )}
        </div>

        {error && (
          <div className="banner-error" role="alert">
            <span>{error}</span>
            <button className="btn-danger-icon" onClick={() => setError("")}>
              ×
            </button>
          </div>
        )}

        <div className="doc-list">
          {documents.length === 0 ? (
            <div className="empty-state" style={{ padding: "32px 12px" }}>
              <FileText size={24} />
              <span>Upload a PDF or DOCX file to start asking questions.</span>
            </div>
          ) : (
            documents.map((doc) => {
              const checked = selectedIds.includes(doc.id);
              return (
                <article
                  key={doc.id}
                  className={`doc-row ${checked ? "selected" : ""}`}
                >
                  <div className="doc-row-top">
                    <label
                      className="doc-checkbox-label"
                      title="Optional: tick to narrow chat or compare selected documents"
                    >
                      <input
                        type="checkbox"
                        checked={checked}
                        onChange={() => toggleSelect(doc.id)}
                        aria-label={`Select ${doc.file_name}`}
                      />
                    </label>
                    <div className="doc-info">
                      <div className="doc-name">{doc.file_name}</div>
                      <div className="doc-meta">
                        <span className={`status-pill status-${doc.status}`}>
                          {doc.status}
                        </span>
                        <span>{doc.file_type.toUpperCase()}</span>
                        <span>{formatBytes(doc.file_size_bytes)}</span>
                        {doc.chunk_count > 0 && <span>{doc.chunk_count} chunks</span>}
                      </div>
                      {doc.error_message && (
                        <div style={{ fontSize: 12, color: "var(--danger)", marginTop: 4 }}>
                          {doc.error_message}
                        </div>
                      )}
                    </div>
                  </div>
                  <div className="doc-actions">
                    {doc.status === "ready" && (
                      <>
                        <button
                          className="btn-ghost"
                          disabled={busy}
                          onClick={() => handleSummarize(doc)}
                        >
                          <Sparkles size={12} />
                          Summarise
                        </button>
                        <button
                          className="btn-ghost"
                          disabled={busy}
                          onClick={() => handleExtract(doc)}
                        >
                          <ListChecks size={12} />
                          Extract
                        </button>
                      </>
                    )}
                    <button
                      className="btn-danger-icon"
                      style={{ marginLeft: "auto" }}
                      aria-label={`Delete ${doc.file_name}`}
                      onClick={() => handleDeleteDoc(doc.id)}
                    >
                      <Trash2 size={14} />
                    </button>
                  </div>
                </article>
              );
            })
          )}
        </div>
      </section>

      {/* Main pane: Grounded Chat */}
      <main className="chat-pane">
        <header className="chat-header">
          <h2 className="pane-title">Knowledge Chat</h2>
          <div className="scope-bar">
            <span className="scope-note">
              {selectedIds.length > 0
                ? `Narrowed to ${selectedIds.length} selected document${selectedIds.length > 1 ? "s" : ""}`
                : "Searching all ready documents automatically"}
            </span>
            {selectedIds.length > 0 && (
              <button
                type="button"
                className="btn-ghost"
                onClick={() => setSelectedIds([])}
              >
                Clear
              </button>
            )}
          </div>
        </header>

        <div className="messages">
          {messages.length === 0 ? (
            <div className="empty-state">
              <h2>Ask your documents anything</h2>
              <p>
                Every answer comes only from your uploaded PDF and DOCX files,
                with exact page or section citations. If an answer isn’t in your
                files, CloudDesk will say so.
              </p>
            </div>
          ) : (
            messages.map((msg, idx) =>
              msg.role === "user" ? (
                <div key={idx} className="message message-user">
                  {msg.content}
                </div>
              ) : (
                <div
                  key={idx}
                  className={`message message-assistant ${
                    msg.is_grounded === false ? "ungrounded" : ""
                  }`}
                >
                  <div className="message-meta-row">
                    {msg.tool_used && <span className="tool-tag">{msg.tool_used}</span>}
                    {msg.retries_used > 0 && (
                      <span>{msg.retries_used} search retr{msg.retries_used > 1 ? "ies" : "y"}</span>
                    )}
                  </div>

                  <div>{msg.content}</div>

                  {msg.key_points && msg.key_points.length > 0 && (
                    <ul className="bullet-list">
                      {msg.key_points.map((pt, i) => (
                        <li key={i}>{pt}</li>
                      ))}
                    </ul>
                  )}

                  {msg.items && msg.items.length > 0 && (
                    <ul className="bullet-list">
                      {msg.items.map((it, i) => (
                        <li key={i}>
                          <strong>{it.category}:</strong> {it.value}{" "}
                          <span style={{ color: "var(--ink-muted)" }}>
                            ({it.file_name}, {it.location})
                          </span>
                        </li>
                      ))}
                    </ul>
                  )}

                  {msg.similarities && msg.similarities.length > 0 && (
                    <div>
                      <strong style={{ fontSize: 13 }}>Similarities</strong>
                      <ul className="bullet-list">
                        {msg.similarities.map((s, i) => (
                          <li key={i}>{s}</li>
                        ))}
                      </ul>
                    </div>
                  )}

                  {msg.differences && msg.differences.length > 0 && (
                    <div>
                      <strong style={{ fontSize: 13 }}>Differences</strong>
                      <ul className="bullet-list">
                        {msg.differences.map((d, i) => (
                          <li key={i}>
                            <strong>{d.aspect}:</strong>{" "}
                            {d.details
                              .map((det) => `${det.file_name} (${det.location}): ${det.value}`)
                              .join(" — ")}
                          </li>
                        ))}
                      </ul>
                    </div>
                  )}

                  {msg.citations && msg.citations.length > 0 && (
                    <div className="citations">
                      {msg.citations.map((c, i) => (
                        <div key={i} className="citation-card">
                          <div className="citation-head">
                            {c.file_name} · {c.location}
                          </div>
                          <div className="citation-snippet">{c.snippet}</div>
                        </div>
                      ))}
                    </div>
                  )}

                  {msg.steps && msg.steps.length > 0 && (
                    <>
                      <button
                        className="steps-toggle"
                        onClick={() =>
                          setOpenTraceIdx((prev) => ({ ...prev, [idx]: !prev[idx] }))
                        }
                      >
                        {openTraceIdx[idx] ? "Hide agent steps" : "Show agent steps"}
                      </button>
                      {openTraceIdx[idx] && (
                        <div className="steps-box">
                          {JSON.stringify(msg.steps, null, 2)}
                        </div>
                      )}
                    </>
                  )}
                </div>
              )
            )
          )}
          {busy && (
            <div className="message message-assistant" style={{ color: "var(--ink-muted)" }}>
              Thinking and checking your documents…
            </div>
          )}
          <div ref={messagesEndRef} />
        </div>

        <form className="chat-form" onSubmit={handleAsk}>
          <textarea
            rows={1}
            placeholder="Ask a question about your documents…"
            value={question}
            onChange={(e) => setQuestion(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "Enter" && !e.shiftKey) {
                e.preventDefault();
                handleAsk(e);
              }
            }}
          />
          <button className="btn-primary" type="submit" disabled={busy || !question.trim()}>
            <Send size={14} />
            Send
          </button>
        </form>
      </main>
    </div>
  );
}
