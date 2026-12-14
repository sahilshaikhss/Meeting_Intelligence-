import { FormEvent, useEffect, useState } from "react";
import { Link, NavLink } from "react-router-dom";
import { AudioLines, BrainCircuit, Captions, Database, Loader2, LogIn, LogOut, MessageSquareText, Palette, ShieldCheck } from "lucide-react";
import { api, postJson } from "../lib/api";

export type Role = "host" | "employee";
export type User = { role: Role; department: string; name: string };
export type Meeting = {
  meeting_id: string; title: string; date: string; summary: string;
  decisions: unknown[]; action_items: unknown[]; has_transcript: boolean
};
export type Job = { job_id: string; status: string; message: string; stage?: number; stage_label?: string; progress?: number; error?: string; result?: Record<string, unknown> };
export type Doc = { doc_id: string; title: string; filename: string; department: string; upload_date: string; num_chunks: number; preview: string };
export type ChatSession = { session_id: string; title: string; updated_at: number; is_pinned: number };
export type ChatFilters = { dates: string[]; source_scopes: string[]; answer_styles: string[]; llm_providers: { value: string; label: string }[] };
export type Source = { source_type?: string; title?: string; date?: string; readable_date?: string; department?: string; speakers?: string; text?: string; rerank_score?: number };
export type Turn = { id: number | string; query: string; answer: string; chunks?: Source[]; elapsed?: number };
export const departments = ["GenAI", "MLOps", "Solutions", "Product"];
export const APPEARANCE_THEMES = [
  { value: "daylight", label: "Daylight" },
  { value: "midnight", label: "Midnight" },
  { value: "forest", label: "Forest" },
  { value: "ocean", label: "Ocean" },
  { value: "violet", label: "Violet" },
] as const;
export type AppearanceTheme = typeof APPEARANCE_THEMES[number]["value"];
const appearanceKey = "meeting-appearance";
function readAppearance(): AppearanceTheme {
  try {
    const saved = window.localStorage.getItem(appearanceKey) || window.localStorage.getItem("meeting-chat-theme");
    return APPEARANCE_THEMES.some(option => option.value === saved) ? saved as AppearanceTheme : "daylight";
  } catch { return "daylight"; }
}
export function useAppearance() {
  const [theme, setThemeState] = useState<AppearanceTheme>(() => readAppearance());
  useEffect(() => {
    const sync = () => setThemeState(readAppearance());
    window.addEventListener("meeting-appearance-change", sync);
    window.addEventListener("storage", sync);
    return () => { window.removeEventListener("meeting-appearance-change", sync); window.removeEventListener("storage", sync); };
  }, []);
  const setTheme = (value: AppearanceTheme) => {
    setThemeState(value);
    try { window.localStorage.setItem(appearanceKey, value); window.localStorage.setItem("meeting-chat-theme", value); } catch {}
    window.dispatchEvent(new Event("meeting-appearance-change"));
  };
  return { theme, setTheme };
}








export const dateToday = () => new Date().toISOString().slice(0, 10);

export function Brand() {
  return <Link className="brand" to="/chat"><span className="brand-mark"><AudioLines size={19} /></span><span>Meeting<span className="brand-soft"> Intelligence</span></span></Link>;
}

export function Topbar({ user, onLogout, compact = false }: { user?: User; onLogout?: () => void; compact?: boolean }) {
  const { theme, setTheme } = useAppearance();
  return <header className="topbar">
    <Brand />
    <nav className="topnav" aria-label="Workspaces">
      {import.meta.env.VITE_AZURE_CHAT_ONLY !== "1" && <NavLink to="/host" className={({ isActive }) => isActive ? "nav-link active" : "nav-link"}><AudioLines size={16} /><span>Host studio</span></NavLink>}
      <NavLink to="/chat" className={({ isActive }) => isActive ? "nav-link active" : "nav-link"}><MessageSquareText size={16} /><span>Team chat</span></NavLink>
    </nav>
    {!compact && <div className="topbar-right">
      <label className="topbar-appearance" title="Choose workspace appearance"><Palette size={16} /><span className="sr-only">Appearance</span><select aria-label="Workspace appearance" value={theme} onChange={event => setTheme(event.target.value as AppearanceTheme)}>{APPEARANCE_THEMES.map(option => <option value={option.value} key={option.value}>{option.label}</option>)}</select></label>
      {user ? <><span className="user-chip"><span className="status-dot" />{user.department}<span className="chip-divider">/</span>{user.role === "host" ? "Host" : user.name}</span><button className="icon-button" onClick={onLogout} title="Sign out" aria-label="Sign out"><LogOut size={17} /></button></> : <span className="secure-note"><LogIn size={16} /> Private workspace</span>}
    </div>}
  </header>;
}

export function LoginPanel({ role, onLogin }: { role: Role; onLogin: (user: User) => void }) {
  const { theme } = useAppearance();
  const [demo, setDemo] = useState(false);
  useEffect(() => { api<{ demo: boolean }>("/config").then(result => setDemo(result.demo)).catch(() => {}); }, []);
  const [department, setDepartment] = useState("GenAI");
  const [name, setName] = useState("");
  const [password, setPassword] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  async function submit(event: FormEvent) {
    event.preventDefault(); setBusy(true); setError("");
    try {
      const result = await api<{ user: User }>("/auth/login", postJson({ role, department, name, password }));
      onLogin(result.user);
    } catch (err) { setError(err instanceof Error ? err.message : "Sign-in failed."); }
    finally { setBusy(false); }
  }
  return <main className="login-stage" data-theme={theme} data-workspace={role}>
    <Topbar />
    <div className="login-content">
    <section className="login-showcase">
      <span className="showcase-mark"><AudioLines size={22} /></span>
      <h2>Turn conversations into shared understanding.</h2>
      <p className="showcase-copy">A clear path from live audio to a searchable transcript, useful decisions, and grounded answers.</p>
      <div className="login-flow">
        <div className="login-flow-step"><span><AudioLines size={18} /></span><b>Capture</b><small>Room audio</small></div>
        <i className="flow-connector" />
        <div className="login-flow-step"><span><Captions size={18} /></span><b>Transcribe</b><small>Speech to text</small></div>
        <i className="flow-connector" />
        <div className="login-flow-step"><span><BrainCircuit size={18} /></span><b>Understand</b><small>Meeting context</small></div>
        <i className="flow-connector" />
        <div className="login-flow-step"><span><Database size={18} /></span><b>Find</b><small>Search and chat</small></div>
      </div>
    </section>
    <section className="login-card">
      <div className="login-orb"><AudioLines size={24} /></div>
      <p className="eyebrow">MEETING INTELLIGENCE · {role === "host" ? "HOST ACCESS" : "TEAM ACCESS"}</p>
      <h1>{role === "host" ? "Open your host studio." : "Search what your team knows."}</h1>
      <p className="muted">Sign in with your department access to continue.</p>
      <form onSubmit={submit} className="login-form">
        {role === "employee" && <label>Your name<input value={name} onChange={e => setName(e.target.value)} placeholder="Name shown in chat" /></label>}
        {demo ? <p>Solutions demo workspace</p> : <label>Department<select value={department} onChange={e => setDepartment(e.target.value)}>{departments.map(item => <option key={item}>{item}</option>)}</select></label>}
        <label>Access code<input type="password" autoComplete="current-password" value={password} onChange={e => setPassword(e.target.value)} required /></label>
        {error && <div className="inline-error">{error}</div>}
        <button className="button primary full" disabled={busy}>{busy ? <Loader2 className="spin" size={17} /> : null}{busy ? "Checking access…" : "Continue"}<span className="button-arrow">↗</span></button>
      </form>
      <p className="login-foot"><ShieldCheck size={14} /> Department data stays scoped to your sign-in.</p>
    </section>
    </div>
  </main>;
}

export function useSignedIn(role?: Role) {
  const [user, setUser] = useState<User>();
  const [checking, setChecking] = useState(true);
  useEffect(() => {
    let alive = true;
    api<{ user: User }>("/auth/me" + (role ? "?role=" + encodeURIComponent(role) : "")).then(({ user: found }) => {
      if (alive && (!role || found.role === role)) setUser(found);
    }).catch(() => {}).finally(() => alive && setChecking(false));
    return () => { alive = false; };
  }, [role]);
  return { user, setUser, checking };
}

export async function signOut(setUser: (user: User | undefined) => void, role?: Role) {
  const path = "/auth/logout" + (role ? "?role=" + encodeURIComponent(role) : "");
  try { await api(path, { method: "POST" }); } finally { setUser(undefined); }
}

