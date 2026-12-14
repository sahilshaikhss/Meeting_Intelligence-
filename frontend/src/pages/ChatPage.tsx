import { FormEvent, useEffect, useMemo, useRef, useState } from "react";
import {
  ArrowUpRight, BookOpen, CalendarDays, ChevronDown, CircleHelp, Cpu, FileDown,
  FileText, ListChecks, Loader2, LogOut, MessageSquare, Mic, PencilLine, Pin,
  Plus, Printer, Search, Send, Settings2, ShieldCheck, Sparkles, Trash2, X
} from "lucide-react";
import { api, postJson } from "../lib/api";
import AnswerContent from "../components/AnswerContent";
import { APPEARANCE_THEMES, LoginPanel, Topbar, signOut, useAppearance, useSignedIn, type AppearanceTheme, type ChatFilters, type ChatSession, type Doc, type Meeting, type Source, type Turn } from "../components/Shared";

const tools = [
  { id: "history", label: "Conversations", icon: MessageSquare },
  { id: "models", label: "Models", icon: Cpu },
  { id: "knowledge", label: "Knowledge base", icon: BookOpen },
  { id: "settings", label: "Settings", icon: Settings2 },
] as const;
type ChatTool = typeof tools[number]["id"];

const allDates = "All Dates";
const documentsOnly = "Company & Dept Docs Only";

function meetingChoices(meetings: Meeting[]) {
  const choices = meetings.map(meeting => ({
    value: "meeting:" + meeting.meeting_id,
    meetingId: meeting.meeting_id,
    date: meeting.date || "",
    label: `${meeting.date || "Undated"} · ${meeting.title?.trim() || "Untitled meeting"}`,
  }));
  const counts = new Map<string, number>();
  for (const choice of choices) {
    counts.set(choice.label, (counts.get(choice.label) ?? 0) + 1);
  }
  for (const choice of choices) {
    if (counts.get(choice.label) === 1) continue;
    // Both legacy and current recording names contain YYYY-MM-DD_HH-MM-SS.
    const timestamp = choice.meetingId.match(/(?:^|_)\d{4}-\d{2}-\d{2}_(\d{2}-\d{2}-\d{2})(?:-|_|$)/);
    const time = timestamp?.[1].replace(/-/g, ":");
    choice.label += " · " + (time || choice.meetingId);
  }
  return choices.sort((a, b) => b.date.localeCompare(a.date) || a.label.localeCompare(b.label));
}

const prompts = [
  { title: "Meeting decisions", question: "What decisions came out of the latest meeting?", icon: FileText },
  { title: "Action items", question: "List action items and who owns each one.", icon: ListChecks },
  { title: "Current blockers", question: "What did the team say about the current blockers?", icon: CircleHelp },
  { title: "Latest meeting", question: "Summarize the last meeting for my department.", icon: CalendarDays },
];

function ChatPage() {
  const { user, setUser, checking } = useSignedIn();
  const { theme, setTheme } = useAppearance();
  const [sessions, setSessions] = useState<ChatSession[]>([]);
  const [activeId, setActiveId] = useState("");
  const [turns, setTurns] = useState<Turn[]>([]);
  const [draft, setDraft] = useState("");
  const [loading, setLoading] = useState(false);
  const [pending, setPending] = useState(false);
  const [voiceRecording, setVoiceRecording] = useState(false);
  const mediaRecorderRef = useRef<MediaRecorder | null>(null);
  const [error, setError] = useState("");
  const [search, setSearch] = useState("");
  const [docs, setDocs] = useState<Doc[]>([]);
  const [meetings, setMeetings] = useState<Meeting[]>([]);
  const [sourcesLoaded, setSourcesLoaded] = useState(false);
  const [tool, setTool] = useState<ChatTool>();
  const closeToolRef = useRef<HTMLButtonElement>(null);
  const toolTriggerRef = useRef<HTMLButtonElement>();
  const conversationRef = useRef<HTMLDivElement>(null);
  const composerRef = useRef<HTMLTextAreaElement>(null);
  const [filterDates, setFilterDates] = useState<string[]>([]);
  const [meetingFilter, setMeetingFilter] = useState(allDates);
  const meetingOptions = useMemo(() => meetingChoices(meetings), [meetings]);
  const availableDates = useMemo(() => {
    if (!sourcesLoaded && !meetingOptions.length) return filterDates;
    return [...new Set(meetingOptions.map(item => item.date).filter(Boolean))];
  }, [meetingOptions, sourcesLoaded, filterDates]);
  const selectedMeeting = meetingOptions.find(item => item.value === meetingFilter);
  const filterUnavailable = meetingFilter !== allDates && !selectedMeeting && !availableDates.includes(meetingFilter);
  const [sourceScope, setSourceScope] = useState("All Sources (Meetings + Docs)");
  const [answerStyle, setAnswerStyle] = useState("Balanced Executive");
  const [llmProviders, setLlmProviders] = useState<ChatFilters["llm_providers"]>([]);
  const [llmProvider, setLlmProvider] = useState(import.meta.env.VITE_AZURE_CHAT_ONLY === "1" ? "azure_openai" : "groq");
  const [includeQuestions, setIncludeQuestions] = useState(true);
  const [includeSources, setIncludeSources] = useState(true);

  function toggleTool(next: ChatTool, trigger: HTMLButtonElement) {
    toolTriggerRef.current = trigger;
    setTool(current => current === next ? undefined : next);
  }
  function closeTool() {
    setTool(undefined);
    toolTriggerRef.current?.focus();
  }
  useEffect(() => { if (tool) closeToolRef.current?.focus(); }, [tool]);
  useEffect(() => {
    const conversation = conversationRef.current;
    if (conversation) conversation.scrollTop = conversation.scrollHeight;
  }, [turns, loading]);
  async function openSession(id: string) {
    setActiveId(id); setTurns([]); setLoading(true); setError("");
    try { const data = await api<{ turns: Turn[] }>("/chat/sessions/" + encodeURIComponent(id)); setTurns(data.turns); }
    catch (err) { setError(err instanceof Error ? err.message : "Could not load this conversation."); }
    finally { setLoading(false); }
  }
  async function newChat() {
    setLoading(true); setError("");
    try {
      const result = await api<{ session_id: string }>("/chat/sessions", postJson({}));
      setActiveId(result.session_id); setTurns([]);
      const rows = await api<ChatSession[]>("/chat/sessions"); setSessions(rows);
    } catch (err) { setError(err instanceof Error ? err.message : "Could not start a conversation."); }
    finally { setLoading(false); }
  }
  useEffect(() => {
    if (!user) return;
    let alive = true;
    setLoading(true); setSourcesLoaded(false);
    setMeetingFilter(allDates); setMeetings([]); setFilterDates([]);
    api<ChatFilters>("/chat/filters").then(value => {
      if (!alive) return;
      setFilterDates(value.dates);
      setLlmProviders(value.llm_providers);
      if (value.llm_providers.length && !value.llm_providers.some(item => item.value === llmProvider)) setLlmProvider(value.llm_providers[0].value);
    }).catch(() => {});
    api<ChatSession[]>("/chat/sessions").then(async rows => {
      if (!alive) return;
      setSessions(rows);
      if (rows.length) await openSession(rows[0].session_id);
      else await newChat();
    }).catch(err => { if (alive) { setError(err.message); setLoading(false); } });
    return () => { alive = false; };
  }, [user?.department]);
  async function sendMessage(event?: FormEvent, suggested?: string) {
    event?.preventDefault();
    const query = (suggested || draft).trim();
    if (!query || pending || loading) return;
    if (filterUnavailable) {
      setError("That meeting or date is no longer available. Choose another entry or clear the filter.");
      return;
    }
    setDraft(""); setPending(true); setError("");
    const localId = "pending-" + Date.now();
    setTurns(previous => [...previous, { id: localId, query, answer: "", chunks: [] }]);
    try {
      let sessionId = activeId;
      if (!sessionId) {
        const created = await api<{ session_id: string }>("/chat/sessions", postJson({}));
        sessionId = created.session_id; setActiveId(sessionId);
      }
      const result = await api<{ answer: string; sources: Source[]; elapsed: number }>("/chat/sessions/" + encodeURIComponent(sessionId) + "/turns", postJson({
        query,
        date_filter: selectedMeeting ? selectedMeeting.date || allDates : meetingFilter,
        meeting_id: selectedMeeting?.meetingId,
        source_scope: sourceScope,
        answer_style: answerStyle,
        llm_provider: llmProvider,
      }));
      setTurns(previous => previous.map(turn => turn.id === localId ? { id: Date.now(), query, answer: result.answer, chunks: result.sources, elapsed: result.elapsed } : turn));
      api<ChatSession[]>("/chat/sessions").then(setSessions).catch(() => {});
    } catch (err) {
      setTurns(previous => previous.filter(turn => turn.id !== localId));
      setDraft(previous => previous || query);
      setError(err instanceof Error ? err.message : "The answer could not be generated.");
    } finally { setPending(false); }
  }
  async function toggleVoice() {
    if (voiceRecording) { mediaRecorderRef.current?.stop(); return; }
    if (!navigator.mediaDevices?.getUserMedia || typeof MediaRecorder === "undefined") {
      setError("This browser does not support microphone recording."); return;
    }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      const recorder = new MediaRecorder(stream);
      const parts: BlobPart[] = [];
      recorder.ondataavailable = event => { if (event.data.size) parts.push(event.data); };
      recorder.onstop = async () => {
        stream.getTracks().forEach(track => track.stop());
        setVoiceRecording(false); mediaRecorderRef.current = null;
        try {
          const audio = new Blob(parts, { type: recorder.mimeType || "audio/webm" });
          const form = new FormData(); form.append("file", audio, "voice.webm");
          const result = await api<{ text: string }>("/chat/transcribe", { method: "POST", body: form });
          setDraft(previous => previous ? previous + " " + result.text : result.text);
        } catch (err) { setError(err instanceof Error ? err.message : "Voice transcription failed."); }
      };
      mediaRecorderRef.current = recorder; recorder.start(); setVoiceRecording(true); setError("");
    } catch (err) { setError(err instanceof Error ? err.message : "Allow microphone access to record a question."); }
  }
  useEffect(() => {
    if (!user) return;
    let alive = true;
    const refreshSources = () => Promise.allSettled([
      api<Doc[]>("/documents"), api<Meeting[]>("/chat/meetings")
    ]).then(([documents, records]) => {
      if (!alive) return;
      if (documents.status === "fulfilled") setDocs(documents.value);
      if (records.status === "fulfilled") setMeetings(records.value);
      setSourcesLoaded(documents.status === "fulfilled" && records.status === "fulfilled");
    });
    void refreshSources();
    const timer = window.setInterval(refreshSources, 15000);
    return () => { alive = false; window.clearInterval(timer); };
  }, [user?.department]);
  async function manageSession(id: string, action: "pin" | "rename" | "delete") {
    const current = sessions.find(row => row.session_id === id);
    let title = current?.title || "";
    if (action === "rename") {
      const entered = window.prompt("Rename this conversation", title);
      if (entered === null || !entered.trim()) return;
      title = entered.trim();
    }
    if (action === "delete" && !window.confirm("Delete this conversation and its saved turns?")) return;
    try {
      await api("/chat/sessions/" + encodeURIComponent(id), { method: "PATCH", body: JSON.stringify({ action, title }) });
      const rows = await api<ChatSession[]>("/chat/sessions"); setSessions(rows);
      if (action === "delete" && activeId === id) {
        setActiveId(""); setTurns([]);
        if (rows.length) await openSession(rows[0].session_id); else await newChat();
      }
    } catch (err) { setError(err instanceof Error ? err.message : "Could not update the conversation."); }
  }
  const filteredSessions = useMemo(() => sessions.filter(row => row.title.toLowerCase().includes(search.toLowerCase())), [sessions, search]);
  function printConversation() { window.print(); }
  const model = llmProviders.find(item => item.value === llmProvider);
  const modelLabel = model?.label || "Groq";
  const activeTool = tools.find(item => item.id === tool);
  const indexedCount = docs.length + meetings.length;
  const busy = loading || pending;

  if (checking) return <div className="loading-page"><Loader2 className="spin" aria-label="Loading" /></div>;
  if (!user) return <LoginPanel role="employee" onLogin={setUser} />;
  return <div className="chat-layout" data-theme={theme} data-include-questions={includeQuestions} data-include-sources={includeSources}
    onKeyDown={event => { if (event.key === "Escape" && tool && !event.defaultPrevented) closeTool(); }}>
    <Topbar compact />
    <div className="chat-workspace">
      <nav className="chat-rail" aria-label="Chat tools">
        <button className="rail-new" title="New conversation" aria-label="New conversation" disabled={busy} onClick={() => { setTool(undefined); void newChat(); composerRef.current?.focus(); }}><Plus size={22} /></button>
        <div className="rail-tools">
          {tools.map(({ id, label, icon: Icon }) => <button key={id} className="rail-button"
            data-tooltip={label} aria-label={label} aria-expanded={tool === id} aria-controls={tool === id ? "chat-tool-drawer" : undefined}
            onClick={event => toggleTool(id, event.currentTarget)}><Icon size={21} /></button>)}
        </div>
      </nav>

      {activeTool && <>
        <div className="drawer-scrim" aria-hidden="true" onClick={closeTool} />
        <aside className="chat-drawer" id="chat-tool-drawer" aria-labelledby="chat-tool-title">
          <header className="drawer-header">
            <div><activeTool.icon size={20} /><h2 id="chat-tool-title">{activeTool.label}</h2></div>
            <button ref={closeToolRef} className="icon-button" onClick={closeTool} aria-label="Close tool panel"><X size={19} /></button>
          </header>
          <div className="drawer-body" key={tool}>
            {tool === "history" && <>
              <label className="drawer-search"><Search size={17} /><span className="sr-only">Find a conversation</span><input value={search} onChange={e => setSearch(e.target.value)} placeholder="Find a conversation" /></label>
              <div className="session-list">
                {filteredSessions.length === 0 && <p className="drawer-copy">No matching conversations.</p>}
                {filteredSessions.map(session => <div className="session-item" data-active={activeId === session.session_id} key={session.session_id}>
                  <button className="session-row" title={session.title} disabled={busy} aria-current={activeId === session.session_id ? "true" : undefined}
                    onClick={() => { void openSession(session.session_id); closeTool(); }}>
                    {session.is_pinned ? <Pin size={15} /> : <MessageSquare size={15} />}<span>{session.title}</span>
                  </button>
                  <div className="session-tools">
                    <button title={session.is_pinned ? "Unpin" : "Pin"} aria-label={session.is_pinned ? "Unpin conversation" : "Pin conversation"} disabled={busy} onClick={() => manageSession(session.session_id, "pin")}><Pin size={14} /></button>
                    <button title="Rename" aria-label="Rename conversation" disabled={busy} onClick={() => manageSession(session.session_id, "rename")}><PencilLine size={14} /></button>
                    <button title="Delete" aria-label="Delete conversation" disabled={busy} onClick={() => manageSession(session.session_id, "delete")}><Trash2 size={14} /></button>
                  </div>
                </div>)}
              </div>
            </>}
            {tool === "models" && <div className="drawer-fields">
              <label>Active model<select value={llmProvider} onChange={event => setLlmProvider(event.target.value)}>
                {llmProviders.length ? llmProviders.map(item => <option value={item.value} key={item.value}>{item.label}</option>) : <option value="groq">Groq</option>}
              </select></label>
              <p className="drawer-copy">Model changes apply to your next question.</p>
            </div>}
            {tool === "knowledge" && <div className="drawer-fields">
              <div className="drawer-counts"><div><strong>{sourcesLoaded ? meetings.length : "–"}</strong><span>Meeting records</span></div><div><strong>{sourcesLoaded ? docs.length : "–"}</strong><span>Indexed documents</span></div></div>
              <label>Sources<select value={sourceScope} onChange={event => {
                setSourceScope(event.target.value);
                if (event.target.value === documentsOnly) setMeetingFilter(allDates);
              }}>
                <option>All Sources (Meetings + Docs)</option><option>{documentsOnly}</option><option>Meeting Reports Only</option><option>Meeting Transcripts Only</option>
              </select></label>
              <label>Meeting date and title<select value={meetingFilter} disabled={sourceScope === documentsOnly}
                title={selectedMeeting?.label} onChange={event => setMeetingFilter(event.target.value)}>
                <option>{allDates}</option>
                {filterUnavailable && <option disabled value={meetingFilter}>Selection unavailable</option>}
                {meetingOptions.length > 0 && <optgroup label="Meetings">
                  {meetingOptions.map(item => <option key={item.value} value={item.value}>{item.label}</option>)}
                </optgroup>}
                {availableDates.length > 0 && <optgroup label="Whole days">
                  {availableDates.map(date => <option key={date} value={date}>{date} · All meetings</option>)}
                </optgroup>}
              </select></label>
              <details className="knowledge-list"><summary>Meeting records ({meetings.length})</summary>
                {meetings.length ? meetings.map(row => <article key={row.meeting_id}><b>{row.title}</b><small>{row.date} · {row.has_transcript ? "Transcript available" : "Transcript missing"}</small>{row.summary && <p>{row.summary}</p>}</article>) : <p>No meeting records are available.</p>}
              </details>
              <details className="knowledge-list"><summary>Reference documents ({docs.length})</summary>
                {docs.length ? docs.map(doc => <article key={doc.doc_id}><b>{doc.title}</b><small>{doc.filename} · {doc.department} · {doc.num_chunks} searchable sections</small>{doc.preview && <p>{doc.preview}</p>}</article>) : <p>No reference documents have been indexed.</p>}
              </details>
            </div>}
            {tool === "settings" && <div className="drawer-fields">
              <label>Answer style<select value={answerStyle} onChange={event => setAnswerStyle(event.target.value)}>
                <option>Balanced Executive</option><option>Ultra-Concise TL;DR</option><option>Deep Technical &amp; Citations</option>
              </select></label>
              <label>Appearance<select value={theme} onChange={event => setTheme(event.target.value as AppearanceTheme)}>
                {APPEARANCE_THEMES.map(option => <option value={option.value} key={option.value}>{option.label}</option>)}
              </select></label>
              <div className="drawer-account"><span className="question-avatar">{user.name.slice(0, 1).toUpperCase()}</span><div><strong>{user.name || "Team member"}</strong><small>{user.department}</small></div></div>
              <button className="button outline" onClick={() => { closeTool(); void signOut(setUser, user.role); }}><LogOut size={16} />Sign out</button>
            </div>}
          </div>
        </aside>
      </>}

      <main className="chat-main">
        <header className="chat-header">
          <div className="chat-title"><span>{user.department} workspace</span><h1>{sessions.find(item => item.session_id === activeId)?.title || "New conversation"}</h1></div>
          <div className="chat-header-actions">
            <button className="model-badge" title={modelLabel} aria-expanded={tool === "models"} aria-label={`Active model: ${modelLabel}`} onClick={event => toggleTool("models", event.currentTarget)}><span className="model-dot" /><span>{modelLabel}</span><ChevronDown size={14} /></button>
            <button className="knowledge-badge" aria-expanded={tool === "knowledge"} aria-label={sourcesLoaded ? `Knowledge base, ${indexedCount} indexed items` : "Knowledge base, index count unavailable"} onClick={event => toggleTool("knowledge", event.currentTarget)}><BookOpen size={16} /><span>{sourcesLoaded ? indexedCount : "–"}<span className="badge-caption"> indexed</span></span></button>
            <details className="export-menu">
              <summary title="Export conversation" aria-label="Export conversation"><FileDown size={16} /><span>PDF</span></summary>
              <div className="export-popover"><strong>Include in PDF</strong><label><input type="checkbox" checked={includeQuestions} onChange={event => setIncludeQuestions(event.target.checked)} />Questions</label><label><input type="checkbox" checked={includeSources} onChange={event => setIncludeSources(event.target.checked)} />Source passages</label><button type="button" className="button primary" onClick={printConversation}><Printer size={15} />Print / save PDF</button></div>
            </details>
          </div>
        </header>
        <div className="conversation-scroll" ref={conversationRef}>
        {loading && <div className="loading-row"><Loader2 size={18} className="spin" />Loading conversation…</div>}
        {turns.length === 0 && !loading ? <div className="welcome-panel">
          <div className="welcome-icon"><Sparkles size={26} /></div>
          <h2>What would you like to find?</h2>
          <p>Ask about decisions, action items, or details from your team’s meetings and reference documents.</p>
          <div className="prompt-grid">{prompts.map(({ title, question, icon: Icon }) => <button className="prompt-card" key={title} disabled={busy} onClick={() => sendMessage(undefined, question)}>
            <span className="prompt-icon"><Icon size={19} /></span><span className="prompt-copy"><strong>{title}</strong><span>{question}</span></span><ArrowUpRight className="prompt-arrow" size={16} />
          </button>)}</div>
        </div> : <div className="turn-list">{turns.map(turn => <article className="turn-block" key={turn.id}>
          <div className="user-question"><span className="question-avatar">{user.name.slice(0, 1).toUpperCase()}</span><p>{turn.query}</p></div>
          <div className="answer-card"><div className="answer-heading"><span className="answer-avatar"><Sparkles size={16} /></span><strong>Meeting Intelligence</strong>{Boolean(turn.chunks?.length) && <span className="answer-verified"><ShieldCheck size={14} />Sources found</span>}</div>
            {turn.answer ? <AnswerContent content={turn.answer} /> : <div className="answer-thinking"><span className="thinking-dots"><i /><i /><i /></span>Searching meeting sources…</div>}
            {turn.chunks?.length ? <details className="source-details"><summary><span><BookOpen size={14} /> Sources used</span><span>{turn.chunks.length} {turn.chunks.length === 1 ? "passage" : "passages"} <ChevronDown size={14} /></span></summary>
              <div className="source-list">{turn.chunks.map((source, index) => <div className="source-card" key={index}><div className="source-meta"><span>Source #{index + 1} · {source.source_type === "company_doc" ? "REFERENCE DOCUMENT" : "MEETING TRANSCRIPT"}</span><span>{source.date || source.readable_date}</span></div><strong>{source.title}</strong><p>{source.text}</p><small>{source.speakers || source.department} · relevance {Math.round((source.rerank_score || 0) * 100)}%</small></div>)}</div>
            </details> : null}
            {turn.elapsed ? <div className="answer-foot"><span>Answered in {turn.elapsed}s</span></div> : null}
          </div>
        </article>)}</div>}
        {error && <div className="chat-error" role="alert">{error}<button aria-label="Dismiss error" onClick={() => setError("")}><X size={14} /></button></div>}
      </div>
      <form className="composer" onSubmit={sendMessage}>
        <button type="button" className={voiceRecording ? "voice-button voice-active" : "voice-button"} onClick={toggleVoice} title={voiceRecording ? "Stop voice question" : "Record a voice question"} aria-label={voiceRecording ? "Stop voice question" : "Record a voice question"}><Mic size={17} /></button>
        <textarea ref={composerRef} aria-label="Ask a question" value={draft} onChange={e => setDraft(e.target.value)} onKeyDown={e => { if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing) { e.preventDefault(); void sendMessage(); } }} placeholder="Ask about a meeting, decision, owner, or blocker…" rows={1} />
        {meetingFilter !== allDates && !voiceRecording
          ? <button type="button" className="composer-hint meeting-filter" aria-label="Clear meeting filter" onClick={() => setMeetingFilter(allDates)}>
              <CalendarDays size={14} /><span>{filterUnavailable ? "Selection unavailable" : selectedMeeting?.label || meetingFilter + " · All meetings"}</span><X size={14} />
            </button>
          : <span className="composer-hint">{voiceRecording ? "Recording a voice question… click the mic to finish" : "Department-scoped answers · press Enter to send"}</span>}
        <button className="send-button" disabled={!draft.trim() || busy} aria-label="Send question">{pending ? <Loader2 className="spin" size={18} /> : <Send size={18} />}</button>
      </form>
      <footer className="chat-disclaimer">AI-generated notes can miss context. Check the cited transcript for decisions that need confirmation.</footer>
      </main>
    </div>
  </div>;
}

export default ChatPage;
