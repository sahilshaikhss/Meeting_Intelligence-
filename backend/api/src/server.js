import "dotenv/config";
import crypto from "node:crypto";
import { existsSync, openAsBlob } from "node:fs";
import { mkdir, unlink } from "node:fs/promises";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import express from "express";
import session from "express-session";
import multer from "multer";

const sourceDir = dirname(fileURLToPath(import.meta.url));
const projectRoot = resolve(sourceDir, "../../..");
if (existsSync(join(projectRoot, ".env"))) process.loadEnvFile?.(join(projectRoot, ".env"));
const production = process.env.NODE_ENV === "production";
const demoMode = process.env.MEETING_DEMO_MODE === "1";
const chatOnly = process.env.MEETING_AZURE_CHAT_ONLY === "1";
if (production && !process.env.SESSION_SECRET) throw new Error("Set SESSION_SECRET before starting the production API.");
const app = express();
const PORT = Number(process.env.API_PORT || 4000);
const WORKER_URL = process.env.WORKER_URL || "http://127.0.0.1:8000";
const departments = new Set(["GenAI", "MLOps", "Solutions", "Product"]);
const uploadDir = process.env.MEETING_UPLOAD_DIR || join(projectRoot, "data", ".uploads");
await mkdir(uploadDir, { recursive: true });

app.use(express.json({ limit: "2mb" }));
if (production) app.set("trust proxy", 1);
app.use(session({
  name: "meeting-intelligence.sid",
  secret: process.env.SESSION_SECRET || crypto.randomBytes(32).toString("hex"),
  resave: false,
  saveUninitialized: false,
  cookie: { httpOnly: true, sameSite: "lax", secure: production, maxAge: 8 * 60 * 60 * 1000 }
}));

const upload = multer({
  dest: uploadDir,
  limits: { fileSize: 500 * 1024 * 1024, files: 1 }
});

function sendError(res, status, message) {
  return res.status(status).json({ error: message });
}

function asyncRoute(handler) {
  return (req, res, next) => Promise.resolve(handler(req, res, next)).catch(next);
}

function getSessionUser(req, allowedRoles) {
  const users = req.session.users || {};
  const activeRole = req.session.activeRole;
  if (activeRole && allowedRoles.includes(activeRole) && users[activeRole]) return users[activeRole];
  for (const role of allowedRoles) if (users[role]) return users[role];
  const legacyUser = req.session.user;
  return legacyUser && allowedRoles.includes(legacyUser.role) ? legacyUser : null;
}

function requireUser(req, res, next) {
  const user = getSessionUser(req, ["host", "employee"]);
  if (!user) return sendError(res, 401, "Sign in to continue.");
  req.user = user;
  next();
}

function requireRole(role) {
  const allowedRoles = Array.isArray(role) ? role : [role];
  return (req, res, next) => {
    const hasSession = Boolean(req.session.user || Object.keys(req.session.users || {}).length);
    const user = getSessionUser(req, allowedRoles);
    if (!user) return sendError(res, hasSession ? 403 : 401, hasSession ? "This page is not available for your account." : "Sign in to continue.");
    req.user = user;
    next();
  };
}

function passwordMatches(input, expected) {
  if (!expected) return false;
  const a = Buffer.from(String(input || ""));
  const b = Buffer.from(String(expected));
  return a.length === b.length && crypto.timingSafeEqual(a, b);
}

async function workerRequest(path, options = {}) {
  const response = await fetch(WORKER_URL + path, options);
  const body = await response.json().catch(() => ({}));
  if (!response.ok) {
    const error = new Error(body.detail || body.error || "Meeting worker request failed.");
    error.status = response.status;
    throw error;
  }
  return body;
}

async function forwardUpload(req, endpoint, fields) {
  if (!req.file) {
    const error = new Error("Choose a file first.");
    error.status = 400;
    throw error;
  }
  try {
    const form = new FormData();
    const blob = await openAsBlob(req.file.path, { type: req.file.mimetype || "application/octet-stream" });
    form.append("file", blob, req.file.originalname);
    for (const [key, value] of Object.entries(fields)) form.append(key, String(value));
    return await workerRequest(endpoint, { method: "POST", body: form });
  } finally {
    await unlink(req.file.path).catch(() => {});
  }
}

app.get("/api/ready", asyncRoute(async (_req, res) => {
  await workerRequest("/health", { signal: AbortSignal.timeout(4000) });
  res.json({ status: "ready" });
}));

app.get("/api/health", (_req, res) => res.json({ status: "ok", service: "api" }));
app.get("/api/config", (_req, res) => res.json({ demo: demoMode }));

app.post("/api/auth/login", (req, res) => {
  const { role, password, name } = req.body || {};
  if (chatOnly && role !== "employee") return sendError(res, 403, "Host access is unavailable.");
  const department = demoMode ? "Solutions" : req.body?.department;
  if (demoMode && role !== "employee") return sendError(res, 403, "Host access is unavailable in the demo.");
  if (!["host", "employee"].includes(role) || !departments.has(department)) {
    return sendError(res, 400, "Choose a valid role and department.");
  }
  const credentialName = department.toUpperCase() + (role === "host" ? "_LEAD_PASSWORD" : "_EMP_CODE");
  const expected = process.env[credentialName];
  if (!expected) return sendError(res, 503, "This department login is not configured in the copied .env file.");
  if (!passwordMatches(password, expected)) return sendError(res, 401, "That password did not match.");
  const user = {
    role,
    department,
    name: String(name || (role === "host" ? "Host" : "Team member")).trim().slice(0, 80)
  };
  req.session.users = { ...(req.session.users || {}), [role]: user };
  req.session.activeRole = role;
  req.session.user = user;
  res.json({ user });
});

app.get("/api/auth/me", (req, res) => {
  const requestedRole = String(req.query.role || "");
  if (requestedRole && !["host", "employee"].includes(requestedRole)) {
    return sendError(res, 400, "Unknown account role.");
  }
  const user = getSessionUser(req, requestedRole ? [requestedRole] : ["host", "employee"]);
  if (!user) return sendError(res, 401, "Sign in to continue.");
  res.json({ user });
});

app.post("/api/auth/logout", (req, res) => {
  const role = String(req.query.role || "");
  if (role) {
    if (!["host", "employee"].includes(role)) return sendError(res, 400, "Unknown account role.");
    const users = { ...(req.session.users || {}) };
    delete users[role];
    req.session.users = users;
    if (req.session.user?.role === role) delete req.session.user;
    if (req.session.activeRole === role) req.session.activeRole = Object.keys(users)[0] || req.session.user?.role;
    if (Object.keys(users).length || req.session.user) return res.json({ ok: true, active_role: req.session.activeRole || req.session.user?.role || null });
  }
  req.session.destroy(() => {
    res.clearCookie("meeting-intelligence.sid");
    res.json({ ok: true });
  });
});

app.get("/api/chat/meetings", requireRole(["employee", "host"]), asyncRoute(async (req, res) => {
  const department = req.user.department;
  res.json(await workerRequest("/meetings?department=" + encodeURIComponent(department)));
}));

app.get("/api/meetings", requireRole("host"), asyncRoute(async (req, res) => {
  const user = req.user;
  res.json(await workerRequest("/meetings?department=" + encodeURIComponent(user.department)));
}));

app.get("/api/meetings/:meetingId", requireRole("host"), asyncRoute(async (req, res) => {
  const user = req.user;
  const url = "/meetings/" + encodeURIComponent(req.params.meetingId) + "?department=" + encodeURIComponent(user.department);
  res.json(await workerRequest(url));
}));

app.delete("/api/meetings/:meetingId", requireRole("host"), asyncRoute(async (req, res) => {
  const department = req.user.department;
  const path = "/meetings/" + encodeURIComponent(req.params.meetingId) + "?department=" + encodeURIComponent(department);
  res.json(await workerRequest(path, { method: "DELETE" }));
}));

app.delete("/api/documents/:docId", requireRole("host"), asyncRoute(async (req, res) => {
  const department = req.user.department;
  const path = "/documents/" + encodeURIComponent(req.params.docId) + "?department=" + encodeURIComponent(department);
  res.json(await workerRequest(path, { method: "DELETE" }));
}));

app.post("/api/recording/start", requireRole("host"), asyncRoute(async (req, res) => {
  const user = req.user;
  const payload = {
    department: user.department,
    title: String(req.body.title || "Meeting").slice(0, 120),
    meeting_date: req.body.meeting_date,
    stt_engine: req.body.stt_engine,
    llm_provider: req.body.llm_provider
  };
  res.json(await workerRequest("/recording/start", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload)
  }));
}));

app.get("/api/recording/status", requireRole("host"), asyncRoute(async (_req, res) => {
  res.json(await workerRequest("/recording/status"));
}));

app.post("/api/recording/mute", requireRole("host"), asyncRoute(async (req, res) => {
  res.json(await workerRequest("/recording/mute", {
    method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ muted: req.body.muted === true })
  }));
}));

app.post("/api/recording/stop", requireRole("host"), asyncRoute(async (_req, res) => {
  res.json(await workerRequest("/recording/stop", { method: "POST" }));
}));

app.post("/api/meetings/upload", requireRole("host"), upload.single("file"), asyncRoute(async (req, res) => {
  const user = req.user;
  res.json(await forwardUpload(req, "/meetings/upload", {
    department: user.department,
    title: req.body.title || "Meeting",
    meeting_date: req.body.meeting_date || new Date().toISOString().slice(0, 10),
    stt_engine: req.body.stt_engine || "groq",
    llm_provider: req.body.llm_provider || "groq"
  }));
}));

app.get("/api/jobs/:jobId", requireRole("host"), asyncRoute(async (req, res) => {
  const job = await workerRequest("/jobs/" + encodeURIComponent(req.params.jobId));
  if (job.department !== req.user.department) return sendError(res, 404, "Job not found.");
  res.json(job);
}));

app.get("/api/documents", requireUser, asyncRoute(async (req, res) => {
  const department = req.user.department;
  res.json(await workerRequest("/documents?department=" + encodeURIComponent(department)));
}));

app.post("/api/documents/upload", requireRole("host"), upload.single("file"), asyncRoute(async (req, res) => {
  const user = req.user;
  const scope = req.body.department_scope || user.department;
  if (scope !== "Company-Wide" && scope !== user.department) return sendError(res, 403, "Hosts can index documents for their department or company-wide.");
  res.json(await forwardUpload(req, "/documents/upload", { department_scope: scope, uploaded_by: user.name }));
}));

app.post("/api/chat/transcribe", requireRole(["employee", "host"]), upload.single("file"), asyncRoute(async (req, res) => {
  res.json(await forwardUpload(req, "/chat/transcribe", {}));
}));
app.get("/api/chat/filters", requireRole(["employee", "host"]), asyncRoute(async (req, res) => {
  const user = req.user;
  res.json(await workerRequest("/chat/filters?department=" + encodeURIComponent(user.department)));
}));
app.get("/api/chat/sessions", requireRole(["employee", "host"]), asyncRoute(async (req, res) => {
  if (demoMode) return res.json(req.session.demoChats || []);
  const user = req.user;
  res.json(await workerRequest("/chat/sessions?department=" + encodeURIComponent(user.department)));
}));

app.post("/api/chat/sessions", requireRole(["employee", "host"]), asyncRoute(async (req, res) => {
  if (demoMode) {
    const session = { session_id: crypto.randomUUID(), title: "New conversation", updated_at: Date.now(), is_pinned: 0, turns: [] };
    req.session.demoChats = [...(req.session.demoChats || []), session];
    return res.json({ session_id: session.session_id });
  }
  const user = req.user;
  res.json(await workerRequest("/chat/sessions", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ department: user.department, user_name: user.name })
  }));
}));

app.patch("/api/chat/sessions/:sessionId", requireRole(["employee", "host"]), asyncRoute(async (req, res) => {
  if (demoMode) {
    const chats = req.session.demoChats || [];
    const chat = chats.find(item => item.session_id === req.params.sessionId);
    if (!chat) return sendError(res, 404, "Chat session not found.");
    if (req.body.action === "delete") req.session.demoChats = chats.filter(item => item !== chat);
    else if (req.body.action === "pin") chat.is_pinned = chat.is_pinned ? 0 : 1;
    else if (req.body.action === "rename") chat.title = String(req.body.title || "").trim().slice(0, 100) || chat.title;
    else return sendError(res, 400, "Unknown chat session action.");
    return res.json({ ok: true });
  }
  const user = req.user;
  const path = "/chat/sessions/" + encodeURIComponent(req.params.sessionId) + "?department=" + encodeURIComponent(user.department);
  res.json(await workerRequest(path, { method: "PATCH", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ ...req.body, department: user.department }) }));
}));
app.get("/api/chat/sessions/:sessionId", requireRole(["employee", "host"]), asyncRoute(async (req, res) => {
  if (demoMode) {
    const chat = (req.session.demoChats || []).find(item => item.session_id === req.params.sessionId);
    return chat ? res.json({ session_id: chat.session_id, turns: chat.turns }) : sendError(res, 404, "Chat session not found.");
  }
  const user = req.user;
  const path = "/chat/sessions/" + encodeURIComponent(req.params.sessionId) + "?department=" + encodeURIComponent(user.department);
  res.json(await workerRequest(path));
}));

app.post("/api/chat/sessions/:sessionId/turns", requireRole(["employee", "host"]), asyncRoute(async (req, res) => {
  if (demoMode) {
    const chat = (req.session.demoChats || []).find(item => item.session_id === req.params.sessionId);
    if (!chat) return sendError(res, 404, "Chat session not found.");
    const result = await workerRequest("/chat/demo/turns?department=Solutions", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ ...req.body, user_name: req.user.name })
    });
    chat.turns.push({ id: crypto.randomUUID(), query: req.body.query, answer: result.answer, chunks: result.sources, elapsed: result.elapsed });
    chat.title = chat.title === "New conversation" ? String(req.body.query).slice(0, 80) : chat.title;
    chat.updated_at = Date.now();
    return res.json(result);
  }
  const user = req.user;
  const path = "/chat/sessions/" + encodeURIComponent(req.params.sessionId) + "/turns?department=" + encodeURIComponent(user.department);
  res.json(await workerRequest(path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ ...req.body, user_name: user.name, ...(chatOnly ? { llm_provider: "azure_openai" } : {}) })
  }));
}));

app.use((error, _req, res, _next) => {
  console.error("[API]", error.message);
  const status = Number(error.status || (error.code === "LIMIT_FILE_SIZE" ? 413 : 500));
  res.status(status).json({ error: error.code === "LIMIT_FILE_SIZE" ? "File is larger than the 500 MB upload limit." : error.message });
});

if (production) {
  const dist = join(projectRoot, "frontend", "dist");
  app.use(express.static(dist));
  app.get(["/", "/chat", "/host"], (_req, res) => res.sendFile(join(dist, "index.html")));
}
app.listen(PORT, production ? "0.0.0.0" : "127.0.0.1", () => {
  console.log("Meeting Intelligence API listening at http://127.0.0.1:" + PORT);
});





