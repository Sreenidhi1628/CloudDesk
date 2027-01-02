import { useCallback, useEffect, useRef, useState } from "react";
import {
  AlignLeft,
  ArrowLeft,
  ArrowRight,
  BookOpen,
  FileText,
  FileType2,
  Folder,
  FolderPlus,
  GitCompare,
  Layers,
  ListChecks,
  LogOut,
  Menu,
  MessageSquareText,
  Mic,
  MicOff,
  Moon,
  Search,
  Send,
  ShieldCheck,
  Square,
  Sun,
  Trash2,
  Upload,
  Volume2,
  X,
} from "lucide-react";
import {
  askAgent,
  compareDocs,
  createFolder,
  deleteDocument,
  deleteFolder,
  extractKeyInfoDoc,
  forgotPassword,
  getMe,
  getStoredToken,
  googleSignIn,
  listDocuments,
  listFolders,
  loginUser,
  logoutUser,
  registerUser,
  resetPassword,
  summarizeDoc,
  uploadDocument,
  wakeServer,
} from "./api";

const THEME_KEY = "clouddesk_theme";
const GOOGLE_CLIENT_ID = (import.meta.env.VITE_GOOGLE_CLIENT_ID || "").trim();
const GOOGLE_CONFIGURED =
  Boolean(GOOGLE_CLIENT_ID) && GOOGLE_CLIENT_ID !== "PASTE_CLIENT_ID";

const SAMPLE_QUESTIONS = [
  "Define the key terms in Unit 1.",
  "Compare the protocols covered in my notes.",
  "List the important dates and exam topics.",
  "Explain the main algorithms with examples.",
];

function formatBytes(bytes) {
  if (!bytes) return "0 B";
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

function getInitials(name) {
  if (!name) return "U";
  const parts = name.trim().split(/\s+/);
  return parts
    .slice(0, 2)
    .map((p) => p[0]?.toUpperCase() || "")
    .join("");
}

export default function App() {
  const [theme, setTheme] = useState(() => localStorage.getItem(THEME_KEY) || "light");
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);

  const [user, setUser] = useState(null);
  const [authChecking, setAuthChecking] = useState(true);
  const [showAuth, setShowAuth] = useState(false); // false = Welcome page, true = Login/Register
  const [authMode, setAuthMode] = useState("login"); // 'login' | 'register' | 'forgot' | 'reset'
  const [authForm, setAuthForm] = useState({ full_name: "", email: "", password: "" });
  const [authError, setAuthError] = useState("");
  const [authSuccess, setAuthSuccess] = useState("");
  const [authSubmitting, setAuthSubmitting] = useState(false);
  const [authSlow, setAuthSlow] = useState(false);
  const [resetToken, setResetToken] = useState("");
  const [newPassword, setNewPassword] = useState("");
  const [confirmPassword, setConfirmPassword] = useState("");
  const [pendingGoogleLink, setPendingGoogleLink] = useState(null); // { id_token, email }
  const [linkPassword, setLinkPassword] = useState("");
  const googleBtnRef = useRef(null);

  const [folders, setFolders] = useState([]);
  const [activeFolder, setActiveFolder] = useState("all"); // 'all' | 'root' | folderId
  const [newFolderName, setNewFolderName] = useState("");

  const [documents, setDocuments] = useState([]);
  const [search, setSearch] = useState("");
  const [selectedIds, setSelectedIds] = useState([]);
  const [uploading, setUploading] = useState(false);
  const [isDragging, setIsDragging] = useState(false);

  const [messages, setMessages] = useState([]);
  const [question, setQuestion] = useState("");
  const [busy, setBusy] = useState(false);
  const [listening, setListening] = useState(false);
  const [voiceNote, setVoiceNote] = useState("");
  const [voiceMode, setVoiceMode] = useState(false);
  const [voicePhase, setVoicePhase] = useState("idle"); // 'idle' | 'listening' | 'thinking' | 'speaking'
  const [speakingIdx, setSpeakingIdx] = useState(null);
  const [openTraceIdx, setOpenTraceIdx] = useState({});
  const [activeCitation, setActiveCitation] = useState({}); // { msgIdx: citIdx }
  const [error, setError] = useState("");
  const [canRetry, setCanRetry] = useState(false);

  const fileInputRef = useRef(null);
  const messagesEndRef = useRef(null);
  const recognitionRef = useRef(null);
  const speechBaseTextRef = useRef("");
  const voiceModeRef = useRef(false);
  const voiceTranscriptRef = useRef("");
  const selectedIdsRef = useRef([]);
  const lastRetryActionRef = useRef(null);

  useEffect(() => {
    selectedIdsRef.current = selectedIds;
  }, [selectedIds]);

  useEffect(() => {
    return () => {
      voiceModeRef.current = false;
      if (recognitionRef.current) {
        try {
          recognitionRef.current.stop();
        } catch {
          // ignore cleanup errors
        }
      }
      if (typeof window !== "undefined" && "speechSynthesis" in window) {
        window.speechSynthesis.cancel();
      }
    };
  }, []);

  useEffect(() => {
    document.documentElement.setAttribute("data-theme", theme);
    localStorage.setItem(THEME_KEY, theme);
  }, [theme]);

  useEffect(() => {
    const params = new URLSearchParams(window.location.search);
    const tokenFromUrl = params.get("reset_token");
    if (tokenFromUrl) {
      setResetToken(tokenFromUrl);
      setAuthMode("reset");
      setShowAuth(true);
      setAuthChecking(false);
      return;
    }
    if (!getStoredToken()) {
      wakeServer();
      setAuthChecking(false);
      return;
    }
    getMe()
      .then((profile) => setUser(profile))
      .catch(() => {
        logoutUser();
        wakeServer();
      })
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

  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, busy]);

  function toggleTheme() {
    setTheme((prev) => (prev === "light" ? "dark" : "light"));
  }

  const completeLoginState = useCallback((loggedInUser) => {
    setUser(loggedInUser);
    setPendingGoogleLink(null);
    setLinkPassword("");
    setMessages([]);
    setSelectedIds([]);
    setActiveFolder("all");
    setAuthForm({ full_name: "", email: "", password: "" });
  }, []);

  const handleGoogleCredential = useCallback(
    async (response) => {
      const idToken = response?.credential;
      if (!idToken) return;
      setAuthError("");
      setAuthSubmitting(true);
      setAuthSlow(false);
      const slowTimer = setTimeout(() => setAuthSlow(true), 3000);
      try {
        const res = await googleSignIn({ id_token: idToken });
        if (res.needsPasswordLink) {
          setPendingGoogleLink({ id_token: idToken, email: res.email });
          setLinkPassword("");
          setAuthError("");
        } else {
          completeLoginState(res.user);
        }
      } catch (err) {
        setAuthError(err.message);
      } finally {
        clearTimeout(slowTimer);
        setAuthSubmitting(false);
        setAuthSlow(false);
      }
    },
    [completeLoginState]
  );

  // Initialize Google Identity Services button on sign-in and create-account pages
  useEffect(() => {
    if (
      user ||
      !showAuth ||
      pendingGoogleLink ||
      !GOOGLE_CONFIGURED ||
      (authMode !== "login" && authMode !== "register")
    ) {
      return undefined;
    }

    let cancelled = false;
    let pollTimer = null;

    const renderGoogleButton = () => {
      if (cancelled || !googleBtnRef.current) return false;
      const gsi = window.google?.accounts?.id;
      if (!gsi) return false;

      gsi.initialize({
        client_id: GOOGLE_CLIENT_ID,
        callback: handleGoogleCredential,
        context: authMode === "login" ? "signin" : "signup",
      });
      googleBtnRef.current.innerHTML = "";
      gsi.renderButton(googleBtnRef.current, {
        theme: theme === "dark" ? "filled_black" : "outline",
        size: "large",
        text: "continue_with",
        shape: "rectangular",
        width: 334,
      });
      return true;
    };

    if (!renderGoogleButton()) {
      pollTimer = setInterval(() => {
        if (renderGoogleButton()) clearInterval(pollTimer);
      }, 250);
    }

    return () => {
      cancelled = true;
      if (pollTimer) clearInterval(pollTimer);
    };
  }, [user, showAuth, pendingGoogleLink, authMode, theme, handleGoogleCredential]);

  async function handleLinkGoogleSubmit(e) {
    e.preventDefault();
    if (!pendingGoogleLink || !linkPassword) return;
    setAuthError("");
    setAuthSubmitting(true);
    try {
      const res = await googleSignIn({
        id_token: pendingGoogleLink.id_token,
        password: linkPassword,
      });
      if (!res.needsPasswordLink) {
        completeLoginState(res.user);
      }
    } catch (err) {
      setAuthError(err.message);
    } finally {
      setAuthSubmitting(false);
    }
  }

  async function handleForgotSubmit(e) {
    e.preventDefault();
    setAuthError("");
    setAuthSuccess("");
    setAuthSubmitting(true);
    try {
      const res = await forgotPassword(authForm.email);
      setAuthSuccess(res.message);
    } catch (err) {
      setAuthError(err.message);
    } finally {
      setAuthSubmitting(false);
    }
  }

  async function handleResetSubmit(e) {
    e.preventDefault();
    setAuthError("");
    setAuthSuccess("");
    if (newPassword.length < 6) {
      setAuthError("Password must be at least 6 characters.");
      return;
    }
    if (newPassword !== confirmPassword) {
      setAuthError("Passwords do not match.");
      return;
    }
    setAuthSubmitting(true);
    try {
      const res = await resetPassword({ token: resetToken, new_password: newPassword });
      setAuthSuccess(res.message);
      setResetToken("");
      setNewPassword("");
      setConfirmPassword("");
      window.history.replaceState({}, document.title, window.location.pathname);
    } catch (err) {
      setAuthError(err.message);
    } finally {
      setAuthSubmitting(false);
    }
  }

  async function handleAuthSubmit(e) {
    e.preventDefault();
    setAuthError("");
    setAuthSubmitting(true);
    setAuthSlow(false);
    const slowTimer = setTimeout(() => setAuthSlow(true), 3000);
    try {
      if (authMode === "register") {
        await registerUser(authForm);
      }
      const res = await loginUser({ email: authForm.email, password: authForm.password });
      completeLoginState(res.user);
    } catch (err) {
      setAuthError(err.message);
    } finally {
      clearTimeout(slowTimer);
      setAuthSubmitting(false);
      setAuthSlow(false);
    }
  }

  function handleLogout() {
    stopVoiceMode();
    stopSpeaking();
    stopListening();
    logoutUser();
    setUser(null);
    setShowAuth(false);
    setAuthMode("login");
    setAuthError("");
    setFolders([]);
    setDocuments([]);
    setMessages([]);
    setSelectedIds([]);
    setError("");
    setMobileMenuOpen(false);
  }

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

  async function uploadSingleFile(file) {
    if (!file) return;
    setError("");
    setUploading(true);
    try {
      const targetFolder =
        activeFolder === "all" || activeFolder === "root" ? null : activeFolder;
      await uploadDocument(file, targetFolder);
      await Promise.all([refreshFolders(), refreshDocuments()]);
    } catch (err) {
      setError(err.message);
    } finally {
      setUploading(false);
    }
  }

  async function handleUploadChange(e) {
    const file = e.target.files?.[0];
    await uploadSingleFile(file);
    e.target.value = "";
  }

  function handleDragOver(e) {
    e.preventDefault();
    if (!isDragging) setIsDragging(true);
  }

  function handleDragLeave(e) {
    e.preventDefault();
    setIsDragging(false);
  }

  async function handleDrop(e) {
    e.preventDefault();
    setIsDragging(false);
    const file = e.dataTransfer?.files?.[0];
    if (file) await uploadSingleFile(file);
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

  function buildSpokenText(msg) {
    // Exclude citations, file/page tags, and bracketed reference markers like [C1]
    const stripRefs = (text) =>
      String(text || "")
        .replace(/\[\s*C\d+\s*\]/gi, "")
        .replace(/\s+/g, " ")
        .trim();

    const parts = [];
    if (msg.content) parts.push(stripRefs(msg.content));
    if (msg.key_points && msg.key_points.length > 0) {
      parts.push(...msg.key_points.map(stripRefs));
    }
    if (msg.items && msg.items.length > 0) {
      parts.push(
        ...msg.items.map((it) => `${stripRefs(it.category)}: ${stripRefs(it.value)}`)
      );
    }
    if (msg.similarities && msg.similarities.length > 0) {
      parts.push("Similarities.", ...msg.similarities.map(stripRefs));
    }
    if (msg.differences && msg.differences.length > 0) {
      parts.push("Differences.");
      for (const diff of msg.differences) {
        const vals = (diff.details || []).map((d) => stripRefs(d.value)).join(". ");
        parts.push(`${stripRefs(diff.aspect)}: ${vals}`);
      }
    }
    return parts.filter(Boolean).join(". ");
  }

  function stopSpeaking() {
    if (typeof window !== "undefined" && "speechSynthesis" in window) {
      window.speechSynthesis.cancel();
    }
    setSpeakingIdx(null);
  }

  function toggleSpeak(msg, idx) {
    if (typeof window === "undefined" || !("speechSynthesis" in window)) {
      setVoiceNote("Read-aloud isn’t supported in this browser.");
      return;
    }

    if (speakingIdx === idx) {
      stopSpeaking();
      return;
    }

    const spokenText = buildSpokenText(msg);
    if (!spokenText) return;

    setVoiceNote("");
    window.speechSynthesis.cancel();

    const utterance = new SpeechSynthesisUtterance(spokenText);
    utterance.lang = "en-IN";
    utterance.onend = () => setSpeakingIdx(null);
    utterance.onerror = () => setSpeakingIdx(null);

    const voices = window.speechSynthesis.getVoices?.() || [];
    const preferred =
      voices.find((v) => v.lang && v.lang.toLowerCase() === "en-in") ||
      voices.find((v) => v.lang && v.lang.toLowerCase().startsWith("en-"));
    if (preferred) utterance.voice = preferred;

    setSpeakingIdx(idx);
    window.speechSynthesis.speak(utterance);
  }

  function stopListening() {
    if (recognitionRef.current) {
      try {
        recognitionRef.current.stop();
      } catch {
        // ignore if already stopped
      }
    }
    setListening(false);
  }

  function toggleListening() {
    if (listening) {
      stopListening();
      setVoiceNote("");
      return;
    }

    const SpeechRecognition =
      window.SpeechRecognition || window.webkitSpeechRecognition;
    if (!SpeechRecognition) {
      setVoiceNote(
        "Voice input isn’t supported in this browser. Try Chrome or Edge."
      );
      return;
    }

    setVoiceNote("");
    speechBaseTextRef.current = question.trim();

    try {
      const recognition = new SpeechRecognition();
      recognition.lang = "en-IN";
      recognition.interimResults = true;
      recognition.continuous = false;

      recognition.onstart = () => {
        setListening(true);
        setVoiceNote("Listening (English — India)… speak your question, then review before sending.");
      };

      recognition.onresult = (event) => {
        let spoken = "";
        for (let i = 0; i < event.results.length; i += 1) {
          spoken += event.results[i][0].transcript;
        }
        const prefix = speechBaseTextRef.current;
        const combined = prefix ? `${prefix} ${spoken.trim()}` : spoken.trim();
        setQuestion(combined);
      };

      recognition.onerror = (event) => {
        setListening(false);
        if (event.error === "not-allowed" || event.error === "service-not-allowed") {
          setVoiceNote(
            "Microphone access was denied. Please allow mic permission in your browser settings."
          );
        } else if (event.error === "no-speech") {
          setVoiceNote("No speech detected. Tap the mic and try again.");
        } else if (event.error === "audio-capture") {
          setVoiceNote("No microphone was found on this device.");
        } else if (event.error !== "aborted") {
          setVoiceNote("Voice input stopped unexpectedly. Please try again.");
        }
      };

      recognition.onend = () => {
        setListening(false);
        setVoiceNote((prev) => (prev.startsWith("Listening") ? "" : prev));
      };

      recognitionRef.current = recognition;
      recognition.start();
    } catch {
      setListening(false);
      setVoiceNote("Could not start microphone. Please check browser permissions.");
    }
  }

  function stopVoiceMode() {
    voiceModeRef.current = false;
    setVoiceMode(false);
    setVoicePhase("idle");
    setVoiceNote("");
    stopSpeaking();
    stopListening();
  }

  function speakForVoiceMode(msg) {
    if (!voiceModeRef.current) return;
    if (typeof window === "undefined" || !("speechSynthesis" in window)) {
      setVoiceNote("Read-aloud isn’t supported in this browser.");
      stopVoiceMode();
      return;
    }

    // Never listen while speaking
    stopListening();
    const spokenText = buildSpokenText(msg);
    if (!spokenText) {
      if (voiceModeRef.current) startVoiceModeListening();
      return;
    }

    window.speechSynthesis.cancel();
    setVoicePhase("speaking");
    const utterance = new SpeechSynthesisUtterance(spokenText);
    utterance.lang = "en-IN";

    const voices = window.speechSynthesis.getVoices?.() || [];
    const preferred =
      voices.find((v) => v.lang && v.lang.toLowerCase() === "en-in") ||
      voices.find((v) => v.lang && v.lang.toLowerCase().startsWith("en-"));
    if (preferred) utterance.voice = preferred;

    const afterSpeak = () => {
      setSpeakingIdx(null);
      if (voiceModeRef.current) {
        startVoiceModeListening();
      } else {
        setVoicePhase("idle");
      }
    };
    utterance.onend = afterSpeak;
    utterance.onerror = afterSpeak;
    window.speechSynthesis.speak(utterance);
  }

  function startVoiceModeListening() {
    if (!voiceModeRef.current) return;
    const SpeechRecognition =
      window.SpeechRecognition || window.webkitSpeechRecognition;
    if (!SpeechRecognition) {
      setVoiceNote("Voice mode isn’t supported in this browser. Try Chrome or Edge.");
      voiceModeRef.current = false;
      setVoiceMode(false);
      setVoicePhase("idle");
      return;
    }

    // Ensure speech output is stopped before opening mic
    if (typeof window !== "undefined" && "speechSynthesis" in window) {
      window.speechSynthesis.cancel();
    }
    setSpeakingIdx(null);
    voiceTranscriptRef.current = "";

    try {
      const recognition = new SpeechRecognition();
      recognition.lang = "en-IN";
      recognition.interimResults = true;
      recognition.continuous = false;

      recognition.onstart = () => {
        setListening(true);
        setVoicePhase("listening");
      };

      recognition.onresult = (event) => {
        let spoken = "";
        for (let i = 0; i < event.results.length; i += 1) {
          spoken += event.results[i][0].transcript;
        }
        voiceTranscriptRef.current = spoken.trim();
        setQuestion(voiceTranscriptRef.current);
      };

      recognition.onerror = (event) => {
        setListening(false);
        if (event.error === "not-allowed" || event.error === "service-not-allowed") {
          setVoiceNote(
            "Microphone access was denied. Please allow mic permission in your browser settings."
          );
          voiceModeRef.current = false;
          setVoiceMode(false);
          setVoicePhase("idle");
        } else if (event.error === "audio-capture") {
          setVoiceNote("No microphone was found on this device.");
          voiceModeRef.current = false;
          setVoiceMode(false);
          setVoicePhase("idle");
        } else if (event.error === "no-speech" && voiceModeRef.current) {
          // Stay ready and gently retry listening when still in Voice mode
          setTimeout(() => {
            if (voiceModeRef.current) startVoiceModeListening();
          }, 400);
        }
      };

      recognition.onend = () => {
        setListening(false);
        if (!voiceModeRef.current) {
          setVoicePhase("idle");
          return;
        }
        const captured = voiceTranscriptRef.current.trim();
        voiceTranscriptRef.current = "";
        if (captured) {
          submitQuestion(captured, { fromVoiceMode: true });
        }
      };

      recognitionRef.current = recognition;
      recognition.start();
    } catch {
      setListening(false);
      setVoiceNote("Could not start Voice mode. Please check microphone permissions.");
      voiceModeRef.current = false;
      setVoiceMode(false);
      setVoicePhase("idle");
    }
  }

  function toggleVoiceMode() {
    if (voiceModeRef.current) {
      stopVoiceMode();
      return;
    }
    const SpeechRecognition =
      window.SpeechRecognition || window.webkitSpeechRecognition;
    if (!SpeechRecognition) {
      setVoiceNote("Voice mode isn’t supported in this browser. Try Chrome or Edge.");
      return;
    }
    setVoiceNote("");
    voiceModeRef.current = true;
    setVoiceMode(true);
    startVoiceModeListening();
  }

  async function submitQuestion(promptText, { fromVoiceMode = false } = {}) {
    const prompt = promptText.trim();
    if (!prompt || busy) return;
    if (listening) stopListening();
    if (!fromVoiceMode && voiceModeRef.current && typeof window !== "undefined" && "speechSynthesis" in window) {
      window.speechSynthesis.cancel();
    }
    setVoiceNote("");
    setError("");
    setQuestion("");
    setMessages((prev) => [...prev, { role: "user", content: prompt }]);
    setBusy(true);
    if (voiceModeRef.current) setVoicePhase("thinking");
    try {
      const res = await askAgent({
        question: prompt,
        documentIds: selectedIdsRef.current,
      });
      const assistantMsg = {
        role: "assistant",
        content: res.content,
        tool_used: res.tool_used,
        is_grounded: res.is_grounded,
        citations: res.citations || [],
        key_points: res.key_points || [],
        items: res.items || [],
        similarities: res.similarities || [],
        differences: res.differences || [],
        steps: res.steps || [],
        retries_used: res.retries_used || 0,
      };
      setMessages((prev) => [...prev, assistantMsg]);
      lastRetryActionRef.current = null;
      setCanRetry(false);
      setBusy(false);
      if (voiceModeRef.current) {
        speakForVoiceMode(assistantMsg);
      }
      return;
    } catch (err) {
      setError(err.message);
      lastRetryActionRef.current = () => submitQuestion(prompt);
      setCanRetry(true);
      if (voiceModeRef.current) stopVoiceMode();
    } finally {
      setBusy(false);
    }
  }

  function handleAsk(e) {
    e.preventDefault();
    submitQuestion(question);
  }

  async function handleSummarize(doc) {
    setError("");
    setCanRetry(false);
    setMessages((prev) => [...prev, { role: "user", content: `Summarise “${doc.file_name}”` }]);
    setBusy(true);
    try {
      const res = await summarizeDoc(doc.id, "brief");
      lastRetryActionRef.current = null;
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
      lastRetryActionRef.current = () => handleSummarize(doc);
      setCanRetry(true);
    } finally {
      setBusy(false);
    }
  }

  async function handleExtract(doc) {
    setError("");
    setCanRetry(false);
    setMessages((prev) => [
      ...prev,
      { role: "user", content: `Extract key information from “${doc.file_name}”` },
    ]);
    setBusy(true);
    try {
      const res = await extractKeyInfoDoc(doc.id);
      lastRetryActionRef.current = null;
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
      lastRetryActionRef.current = () => handleExtract(doc);
      setCanRetry(true);
    } finally {
      setBusy(false);
    }
  }

  async function handleCompare() {
    if (selectedIds.length < 2) return;
    setError("");
    setCanRetry(false);
    setMessages((prev) => [
      ...prev,
      { role: "user", content: `Compare ${selectedIds.length} selected documents` },
    ]);
    setBusy(true);
    try {
      const res = await compareDocs(selectedIds.slice(0, 5));
      lastRetryActionRef.current = null;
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
      lastRetryActionRef.current = () => handleCompare();
      setCanRetry(true);
    } finally {
      setBusy(false);
    }
  }

  function selectFolder(folderKey) {
    setActiveFolder(folderKey);
    setMobileMenuOpen(false);
  }

  if (authChecking) {
    return (
      <div className="auth-form-side" style={{ minHeight: "100dvh" }}>
        <div className="typing-indicator">
          <div className="typing-dots">
            <span />
            <span />
            <span />
          </div>
          <span>Loading CloudDesk…</span>
        </div>
      </div>
    );
  }

  /* =====================================================================
     WELCOME PAGE (before login)
     ===================================================================== */
  if (!user && !showAuth) {
    return (
      <div className="welcome-page">
        <button
          type="button"
          className="btn-ghost auth-theme-btn"
          onClick={toggleTheme}
          aria-label="Toggle colour theme"
        >
          {theme === "light" ? <Moon size={15} /> : <Sun size={15} />}
          {theme === "light" ? "Dark" : "Light"}
        </button>

        <main className="welcome-card">
          <div className="welcome-card-mark">
            <BookOpen size={22} />
          </div>
          <h1>CloudDesk</h1>
          <p>
            A quiet workspace for your lecture notes, PDFs, and Word handouts.
            Ask questions and see the exact page behind every answer.
          </p>
          <button
            type="button"
            className="btn-primary welcome-cta"
            onClick={() => {
              setAuthMode("login");
              setAuthError("");
              setShowAuth(true);
            }}
          >
            Get started
            <ArrowRight size={16} />
          </button>
        </main>
      </div>
    );
  }

  /* =====================================================================
     SPLIT-SCREEN LOGIN / REGISTER
     ===================================================================== */
  if (!user) {
    return (
      <div className="auth-screen">
        <section className="auth-hero">
          <div className="auth-brand">
            <div className="brand-mark">
              <BookOpen size={15} />
            </div>
            <span className="brand-name">CloudDesk</span>
          </div>

          <div className="auth-hero-inner">
            <h2>Keep your study notes close and cited.</h2>
            <p className="auth-hero-lead">
              File your PDFs and Word documents into folders. Every answer comes
              only from your own notes, with the file name and page beside it.
            </p>

            <div className="auth-notes">
              <div className="auth-note-item">
                <div className="auth-note-icon">
                  <ShieldCheck size={17} />
                </div>
                <div>
                  <div className="auth-note-title">Answers grounded in your files</div>
                  <div className="auth-note-desc">
                    If a fact is not in your notes, CloudDesk tells you plainly.
                  </div>
                </div>
              </div>

              <div className="auth-note-item">
                <div className="auth-note-icon">
                  <MessageSquareText size={17} />
                </div>
                <div>
                  <div className="auth-note-title">Searches every ready document</div>
                  <div className="auth-note-desc">
                    Ask across all units at once and see where files disagree.
                  </div>
                </div>
              </div>

              <div className="auth-note-item">
                <div className="auth-note-icon">
                  <GitCompare size={17} />
                </div>
                <div>
                  <div className="auth-note-title">Summaries, key facts, and comparisons</div>
                  <div className="auth-note-desc">
                    Turn long chapters into concise revision notes in one click.
                  </div>
                </div>
              </div>
            </div>
          </div>

          <div className="auth-hero-foot">
            Private workspace for PDF and DOCX notes.
          </div>
        </section>

        <section className="auth-form-side">
          <button
            type="button"
            className="btn-ghost auth-back-btn"
            onClick={() => {
              setAuthError("");
              setShowAuth(false);
            }}
          >
            <ArrowLeft size={15} />
            Back
          </button>

          <button
            type="button"
            className="btn-ghost auth-theme-btn"
            onClick={toggleTheme}
            aria-label="Toggle colour theme"
          >
            {theme === "light" ? <Moon size={15} /> : <Sun size={15} />}
            {theme === "light" ? "Dark" : "Light"}
          </button>

          <div className="auth-card">
            <h1>
              {authMode === "login" && "Welcome to CloudDesk"}
              {authMode === "register" && "Create your account"}
              {authMode === "forgot" && "Reset your password"}
              {authMode === "reset" && "Set new password"}
            </h1>
            <p className="auth-sub">
              {authMode === "login" && "Sign in to access your private folders and document chat."}
              {authMode === "register" && "Start organising and chatting with your documents privately."}
              {authMode === "forgot" && "Enter your account email and we will send a single-use reset link."}
              {authMode === "reset" && "Choose a new password for your CloudDesk account."}
            </p>

            {authError && (
              <div className="banner-error" style={{ margin: 0 }} role="alert">
                <span>{authError}</span>
              </div>
            )}

            {authSuccess && (
              <div className="banner-success" role="status">
                {authSuccess}
              </div>
            )}

            {authMode === "forgot" ? (
              <>
                <form className="auth-form" onSubmit={handleForgotSubmit}>
                  <div className="auth-field">
                    <label htmlFor="forgot-email">Email address</label>
                    <input
                      id="forgot-email"
                      type="email"
                      required
                      value={authForm.email}
                      onChange={(e) => setAuthForm((f) => ({ ...f, email: e.target.value }))}
                      placeholder="you@example.com"
                    />
                  </div>
                  <button className="btn-primary" type="submit" disabled={authSubmitting}>
                    {authSubmitting ? "Sending link…" : "Send reset link"}
                  </button>
                </form>
                <div className="auth-switch">
                  <button
                    type="button"
                    onClick={() => {
                      setAuthMode("login");
                      setAuthError("");
                      setAuthSuccess("");
                    }}
                  >
                    Back to sign in
                  </button>
                </div>
              </>
            ) : authMode === "reset" ? (
              <>
                {!authSuccess && (
                  <form className="auth-form" onSubmit={handleResetSubmit}>
                    <div className="auth-field">
                      <label htmlFor="new-password">New password</label>
                      <input
                        id="new-password"
                        type="password"
                        required
                        minLength={6}
                        value={newPassword}
                        onChange={(e) => setNewPassword(e.target.value)}
                        placeholder="At least 6 characters"
                      />
                    </div>
                    <div className="auth-field">
                      <label htmlFor="confirm-password">Confirm password</label>
                      <input
                        id="confirm-password"
                        type="password"
                        required
                        minLength={6}
                        value={confirmPassword}
                        onChange={(e) => setConfirmPassword(e.target.value)}
                        placeholder="Re-enter your new password"
                      />
                    </div>
                    <button className="btn-primary" type="submit" disabled={authSubmitting}>
                      {authSubmitting ? "Updating password…" : "Update password"}
                    </button>
                  </form>
                )}
                <div className="auth-switch">
                  <button
                    type="button"
                    onClick={() => {
                      setAuthMode("login");
                      setAuthError("");
                      setAuthSuccess("");
                      window.history.replaceState({}, document.title, window.location.pathname);
                    }}
                  >
                    Back to sign in
                  </button>
                </div>
              </>
            ) : pendingGoogleLink ? (
              <form className="google-link-box" onSubmit={handleLinkGoogleSubmit}>
                <p>
                  An account already exists for <strong>{pendingGoogleLink.email}</strong>.
                  Enter your CloudDesk password once to link Google sign-in.
                </p>
                <div className="auth-field">
                  <label htmlFor="link-password">Existing password</label>
                  <input
                    id="link-password"
                    type="password"
                    required
                    value={linkPassword}
                    onChange={(e) => setLinkPassword(e.target.value)}
                    placeholder="Enter your password"
                  />
                </div>
                <div className="google-link-actions">
                  <button
                    type="button"
                    className="btn-ghost"
                    onClick={() => {
                      setPendingGoogleLink(null);
                      setLinkPassword("");
                      setAuthError("");
                    }}
                  >
                    Cancel
                  </button>
                  <button className="btn-primary" type="submit" disabled={authSubmitting}>
                    {authSubmitting ? "Linking…" : "Link Google account"}
                  </button>
                </div>
              </form>
            ) : (
              <>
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
                    <label htmlFor="email">Email address</label>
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
                    <div className="auth-label-row">
                      <label htmlFor="password">Password</label>
                      {authMode === "login" && (
                        <button
                          type="button"
                          className="auth-inline-link"
                          onClick={() => {
                            setAuthMode("forgot");
                            setAuthError("");
                            setAuthSuccess("");
                          }}
                        >
                          Forgot password?
                        </button>
                      )}
                    </div>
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
                      ? authMode === "login"
                        ? "Signing in…"
                        : "Creating account…"
                      : authMode === "login"
                      ? "Sign in"
                      : "Create account"}
                  </button>
                  {authSlow && (
                    <p className="auth-sub" style={{ margin: 0, textAlign: "center", fontSize: 12.5 }}>
                      Server is waking up, this can take up to 50 seconds on the free plan.
                    </p>
                  )}
                </form>

                {GOOGLE_CONFIGURED && (
                  <>
                    <div className="auth-divider">or</div>
                    <div className="google-btn-wrap" ref={googleBtnRef} />
                  </>
                )}
              </>
            )}

            {(authMode === "login" || authMode === "register") && (
              <div className="auth-switch">
                {authMode === "login" ? (
                  <>
                    New to CloudDesk?{" "}
                    <button
                      type="button"
                      onClick={() => {
                        setAuthMode("register");
                        setAuthError("");
                        setAuthSuccess("");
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
                        setAuthSuccess("");
                      }}
                    >
                      Sign in
                    </button>
                  </>
                )}
              </div>
            )}
          </div>
        </section>
      </div>
    );
  }

  /* =====================================================================
     MAIN WORKSPACE
     ===================================================================== */
  return (
    <div className="app-shell">
      <div
        className={`sidebar-backdrop ${mobileMenuOpen ? "open" : ""}`}
        onClick={() => setMobileMenuOpen(false)}
      />

      {/* Dark Sidebar */}
      <aside className={`sidebar ${mobileMenuOpen ? "open" : ""}`}>
        <div className="brand" style={{ justifyContent: "space-between" }}>
          <span style={{ display: "flex", alignItems: "center", gap: 10 }}>
            <div className="brand-mark">
              <BookOpen size={15} />
            </div>
            <span className="brand-name">CloudDesk</span>
          </span>
          <button
            type="button"
            className="sidebar-icon-btn mobile-menu-btn"
            onClick={() => setMobileMenuOpen(false)}
            aria-label="Close menu"
          >
            <X size={16} />
          </button>
        </div>

        <div>
          <div className="sidebar-section-label">Library</div>
          <div className="folder-list">
            <button
              className={`folder-item ${activeFolder === "all" ? "active" : ""}`}
              onClick={() => selectFolder("all")}
            >
              <span className="folder-item-left">
                <Layers size={15} />
                <span>All Documents</span>
              </span>
            </button>
            <button
              className={`folder-item ${activeFolder === "root" ? "active" : ""}`}
              onClick={() => selectFolder("root")}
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
                onClick={() => selectFolder(folder.id)}
                onKeyDown={(e) => {
                  if (e.key === "Enter" || e.key === " ") selectFolder(folder.id);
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
            <button
              className="sidebar-icon-btn"
              type="submit"
              aria-label="Create folder"
              title="Create folder"
            >
              <FolderPlus size={15} />
            </button>
          </form>
        </div>

        <div className="sidebar-footer">
          <div className="profile-card">
            <div className="avatar">{getInitials(user.full_name)}</div>
            <div className="profile-meta">
              <div className="profile-name">{user.full_name}</div>
              <div className="profile-email" title={user.email}>
                {user.email}
              </div>
            </div>
          </div>
          <div className="sidebar-footer-actions">
            <button
              type="button"
              className="sidebar-icon-btn"
              onClick={toggleTheme}
              aria-label="Toggle theme"
            >
              {theme === "light" ? <Moon size={13} /> : <Sun size={13} />}
              {theme === "light" ? "Dark" : "Light"}
            </button>
            <button
              type="button"
              className="sidebar-icon-btn"
              onClick={handleLogout}
              aria-label="Sign out"
            >
              <LogOut size={13} />
              Sign out
            </button>
          </div>
        </div>
      </aside>

      {/* Documents Pane */}
      <section className="docs-pane">
        <div className="pane-header">
          <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
            <button
              type="button"
              className="btn-ghost mobile-menu-btn"
              onClick={() => setMobileMenuOpen(true)}
              aria-label="Open folders menu"
            >
              <Menu size={16} />
            </button>
            <h1 className="pane-title">Documents</h1>
          </div>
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
          <div
            className={`dropzone ${isDragging ? "dragging" : ""}`}
            role="button"
            tabIndex={0}
            onClick={() => fileInputRef.current?.click()}
            onKeyDown={(e) => {
              if (e.key === "Enter" || e.key === " ") fileInputRef.current?.click();
            }}
            onDragOver={handleDragOver}
            onDragLeave={handleDragLeave}
            onDrop={handleDrop}
          >
            <div className="dropzone-icon">
              <Upload size={16} />
            </div>
            <div className="dropzone-text">
              <strong>
                {uploading
                  ? "Uploading & indexing…"
                  : isDragging
                  ? "Drop your file here"
                  : "Drag & drop PDF or DOCX"}
              </strong>
              <span>or click to browse, max 10 MB</span>
            </div>
          </div>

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
            <button className="btn-primary" disabled={busy} onClick={handleCompare}>
              <GitCompare size={14} />
              Compare {selectedIds.length} selected
            </button>
          )}
        </div>

        {error && (
          <div className="banner-error" role="alert">
            <span>{error}</span>
            <span style={{ display: "inline-flex", alignItems: "center", gap: 6, flexShrink: 0 }}>
              {canRetry && lastRetryActionRef.current && (
                <button
                  type="button"
                  className="btn-ghost"
                  disabled={busy}
                  onClick={() => {
                    const fn = lastRetryActionRef.current;
                    setError("");
                    setCanRetry(false);
                    if (fn) fn();
                  }}
                >
                  Retry
                </button>
              )}
              <button
                className="btn-danger-icon"
                onClick={() => {
                  setError("");
                  setCanRetry(false);
                }}
                aria-label="Dismiss error"
              >
                <X size={14} />
              </button>
            </span>
          </div>
        )}

        <div className="doc-list">
          {documents.length === 0 ? (
            <div className="empty-state">
              <FileText size={26} />
              <span>Upload a PDF or DOCX file to start asking questions.</span>
            </div>
          ) : (
            documents.map((doc) => {
              const checked = selectedIds.includes(doc.id);
              const isPdf = doc.file_type === "pdf";
              return (
                <article
                  key={doc.id}
                  className={`doc-card ${checked ? "selected" : ""}`}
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
                    <div
                      className={`file-badge-icon ${
                        isPdf ? "file-badge-pdf" : "file-badge-docx"
                      }`}
                      aria-hidden="true"
                    >
                      {isPdf ? <FileText size={18} /> : <FileType2 size={18} />}
                    </div>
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
                          <AlignLeft size={12} />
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

      {/* Main Chat Pane */}
      <main className="chat-pane">
        <header className="chat-header">
          <div className="chat-header-left">
            <h2 className="pane-title">Knowledge Chat</h2>
          </div>
          <div className="scope-bar">
            <span className="scope-pill">
              {selectedIds.length > 0
                ? `Narrowed to ${selectedIds.length} doc${selectedIds.length > 1 ? "s" : ""}`
                : "Searching all ready docs"}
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
            <button
              type="button"
              role="switch"
              aria-checked={voiceMode}
              className={`voice-mode-toggle ${voiceMode ? "active" : ""}`}
              onClick={toggleVoiceMode}
            >
              <Mic size={13} />
              Voice mode
            </button>
          </div>
        </header>

        {voiceMode && (
          <div className={`voice-phase-bar voice-phase-${voicePhase}`} role="status">
            <span className="voice-phase-left">
              <span className="voice-phase-dot" />
              <span>
                {voicePhase === "listening" && "Listening… speak your question"}
                {voicePhase === "thinking" && "Thinking… searching your documents"}
                {voicePhase === "speaking" && "Speaking… mic paused"}
                {voicePhase === "idle" && "Voice mode ready"}
              </span>
            </span>
            <button
              type="button"
              className="voice-stop-btn"
              onClick={stopVoiceMode}
            >
              <Square size={11} />
              Stop
            </button>
          </div>
        )}

        <div className="messages">
          {messages.length === 0 ? (
            <div className="welcome-screen">
              <div className="welcome-badge">
                <BookOpen size={20} />
              </div>
              <h2>Ask about your notes</h2>
              <p>
                CloudDesk searches all of your ready PDF and DOCX files and shows
                the page or section behind every answer.
              </p>
              <div className="sample-grid">
                {SAMPLE_QUESTIONS.map((sample) => (
                  <button
                    key={sample}
                    type="button"
                    className="sample-chip"
                    onClick={() => submitQuestion(sample)}
                  >
                    {sample}
                  </button>
                ))}
              </div>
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
                      <span>
                        {msg.retries_used} search retr{msg.retries_used > 1 ? "ies" : "y"}
                      </span>
                    )}
                    <button
                      type="button"
                      className={`speak-btn ${speakingIdx === idx ? "speaking" : ""}`}
                      onClick={() => toggleSpeak(msg, idx)}
                      aria-label={speakingIdx === idx ? "Stop reading aloud" : "Read answer aloud"}
                      title={speakingIdx === idx ? "Stop" : "Read aloud"}
                    >
                      {speakingIdx === idx ? <Square size={11} /> : <Volume2 size={13} />}
                      {speakingIdx === idx ? "Stop" : "Listen"}
                    </button>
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
                      <span className="citations-label">Sources</span>
                      <div className="citation-chips">
                        {msg.citations.map((c, i) => {
                          const isOpen = activeCitation[idx] === i;
                          return (
                            <button
                              key={i}
                              type="button"
                              className={`citation-chip ${isOpen ? "active" : ""}`}
                              onClick={() =>
                                setActiveCitation((prev) => ({
                                  ...prev,
                                  [idx]: isOpen ? null : i,
                                }))
                              }
                            >
                              <FileText size={12} />
                              <span>
                                {c.file_name} · {c.location}
                              </span>
                            </button>
                          );
                        })}
                      </div>
                      {activeCitation[idx] != null &&
                        msg.citations[activeCitation[idx]] && (
                          <div className="citation-snippet-box">
                            {msg.citations[activeCitation[idx]].snippet}
                          </div>
                        )}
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
            <div className="message message-assistant">
              <div className="typing-indicator">
                <div className="typing-dots">
                  <span />
                  <span />
                  <span />
                </div>
                <span>Searching your documents and verifying citations…</span>
              </div>
            </div>
          )}
          <div ref={messagesEndRef} />
        </div>

        {voiceNote && (
          <div className={`voice-note ${listening ? "active" : ""}`} role="status">
            {voiceNote}
          </div>
        )}

        <form className="chat-form" onSubmit={handleAsk} style={voiceNote ? { borderTop: "none", paddingTop: 10 } : undefined}>
          <textarea
            rows={1}
            placeholder="Ask a question across your documents…"
            value={question}
            onChange={(e) => setQuestion(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "Enter" && !e.shiftKey) {
                e.preventDefault();
                handleAsk(e);
              }
            }}
          />
          <button
            className={`mic-btn ${listening ? "listening" : ""}`}
            type="button"
            disabled={busy}
            onClick={toggleListening}
            aria-label={listening ? "Stop voice input" : "Start voice input (English, India)"}
            title={listening ? "Stop listening" : "Speak your question (en-IN)"}
          >
            {listening ? <MicOff size={17} /> : <Mic size={17} />}
          </button>
          <button
            className="btn-primary"
            type="submit"
            disabled={busy || !question.trim()}
          >
            <Send size={15} />
            Send
          </button>
        </form>
      </main>
    </div>
  );
}
