/// <reference types="vite/client" />
import { FormEvent, useEffect, useRef, useState } from "react";
import {
  Activity, AudioLines, BookOpen, CalendarDays, CheckCircle2, Clock3, FileText,
  Headphones, Loader2, Mic, MicOff, Search, Trash2, Upload, X
} from "lucide-react";
import { api, postJson, uploadWithProgress } from "../lib/api";
import { dateToday, LoginPanel, signOut, Topbar, useAppearance, useSignedIn, type Doc, type Job, type Meeting } from "../components/Shared";

const PIPELINE_STEPS = [
  { number: 1, title: "Audio capture", detail: "Record or upload" },
  { number: 2, title: "Transcription", detail: "Convert audio to text" },
  { number: 3, title: "Refinement", detail: "Clean the transcript and build the report" },
  { number: 4, title: "Indexing", detail: "Make the meeting searchable" },
];

function formatDuration(seconds: number) {
  const hours = Math.floor(seconds / 3600);
  const minutes = Math.floor((seconds % 3600) / 60).toString().padStart(2, "0");
  const remainder = (seconds % 60).toString().padStart(2, "0");
  return hours ? hours + ":" + minutes + ":" + remainder : minutes + ":" + remainder;
}

function pipelineStepState(job: Job | undefined, step: number) {
  if (!job) return "upcoming";
  const current = Number(job.stage || 1);
  if (job.status === "completed" || step < current) return "complete";
  if (job.status === "failed" && step === current) return "failed";
  if (step === current) return "current";
  return "upcoming";
}

function pipelineStepCaption(job: Job | undefined, step: number, detail: string) {
  if (!job) return detail;
  const current = Number(job.stage || 1);
  if (job.status === "completed" || step < current) return "Complete";
  if (job.status === "failed" && step === current) return "Stopped here";
  if (step === current) return job.stage_label || "In progress";
  return "Waiting";
}

const browserCapture = import.meta.env.PROD;
function HostPage() {
  const recorder = useRef<MediaRecorder>();
  useEffect(() => () => {
    const current = recorder.current;
    if (current) {
      current.onstop = null;
      if (current.state !== "inactive") current.stop();
      current.stream.getTracks().forEach(track => track.stop());
    }
  }, []);
  const { theme } = useAppearance();
  const { user, setUser, checking } = useSignedIn("host");
  const [title, setTitle] = useState("Team Sync");
  const [date, setDate] = useState(dateToday());
  const [stt, setStt] = useState("groq");
  const [llm, setLlm] = useState("azure_openai");
  const [meetings, setMeetings] = useState<Meeting[]>([]);
  const [docs, setDocs] = useState<Doc[]>([]);
  const [jobId, setJobId] = useState("");
  const [job, setJob] = useState<Job>();
  const [audioFile, setAudioFile] = useState<File>();
  const [documentFile, setDocumentFile] = useState<File>();
  const [docScope, setDocScope] = useState("Company-Wide");
  const [loading, setLoading] = useState(false);
  const [upload, setUpload] = useState<{ percent: number | null }>();
  const [uploadFailure, setUploadFailure] = useState("");
  const [documentBusy, setDocumentBusy] = useState(false);
  const audioInput = useRef<HTMLInputElement>(null);
  const documentInput = useRef<HTMLInputElement>(null);
  const pipelineRef = useRef<HTMLElement>(null);
  const [notice, setNotice] = useState("");
  const [error, setError] = useState("");
  const [meetingDetail, setMeetingDetail] = useState<Record<string, unknown>>();
  const [libraryOpen, setLibraryOpen] = useState(false);
  const [activeTab, setActiveTab] = useState<"capture" | "meetings" | "documents">("capture");
  const [meetingSearch, setMeetingSearch] = useState("");
  const [recordingStartedAt, setRecordingStartedAt] = useState<number | null>(null);
  const [elapsedSeconds, setElapsedSeconds] = useState(0);
  const [microphoneMuted, setMicrophoneMuted] = useState(false);
  const [muteBusy, setMuteBusy] = useState(false);
  const [microphoneLevel, setMicrophoneLevel] = useState(0);
  const [microphoneSignal, setMicrophoneSignal] = useState("idle");

  async function refresh() {
    if (!user) return;
    const [meetingRows, docRows] = await Promise.all([
      api<Meeting[]>("/meetings"),
      api<Doc[]>("/documents")
    ]);
    setMeetings(meetingRows); setDocs(docRows);
  }
  useEffect(() => { refresh().catch(err => setError(err.message)); }, [user?.department]);
  useEffect(() => {
    if (job?.status !== "recording" || recordingStartedAt === null) return;
    const update = () => setElapsedSeconds(Math.floor((Date.now() - recordingStartedAt) / 1000));
    update();
    const timer = window.setInterval(update, 1000);
    return () => window.clearInterval(timer);
  }, [job?.status, recordingStartedAt]);
  useEffect(() => {
    if (job?.status !== "recording") { setMicrophoneLevel(0); setMicrophoneSignal("idle"); return; }
    if (browserCapture) return;
    let alive = true;
    const poll = async () => {
      try {
        const status = await api<{ active: boolean; muted: boolean; mic_level: number }>("/recording/status");
        if (!alive) return;
        setMicrophoneMuted(status.muted); setMicrophoneLevel(status.mic_level);
        setMicrophoneSignal(!status.active ? "idle" : status.muted ? "muted" : status.mic_level >= 0.005 ? "signal" : "quiet");
      } catch { if (alive) setMicrophoneSignal("unavailable"); }
    };
    void poll();
    const timer = window.setInterval(() => { void poll(); }, 500);
    return () => { alive = false; window.clearInterval(timer); };
  }, [job?.status]);
  useEffect(() => {
    if (!jobId) return;
    let alive = true;
    let timer: number | undefined;
    const poll = async () => {
      try {
        const latest = await api<Job>("/jobs/" + encodeURIComponent(jobId));
        if (!alive) return;
        setJob(latest);
        if (latest.status === "completed" || latest.status === "failed") {
          setLoading(false);
          if (latest.status === "completed") refresh().catch(() => {});
          return;
        }
      } catch (err) {
        if (alive) setError(err instanceof Error ? err.message : "Could not read job status.");
      }
      if (alive) timer = window.setTimeout(poll, 1800);
    };
    void poll();
    return () => { alive = false; window.clearTimeout(timer); };
  }, [jobId]);

  async function startRecording() {
    setError(""); setNotice(""); setUploadFailure(""); setLoading(true);
    try {
      if (browserCapture) {
        const mime = ["audio/webm;codecs=opus", "audio/mp4", "audio/ogg"].find(type => MediaRecorder.isTypeSupported(type));
        if (!mime) throw new Error("Use the audio file upload in this browser.");
        const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
        try {
          const current = new MediaRecorder(stream, { mimeType: mime });
          recorder.current = current;
          const chunks: Blob[] = [];
          current.ondataavailable = event => { if (event.data.size) chunks.push(event.data); };
          current.onstop = () => {
            stream.getTracks().forEach(track => track.stop());
            recorder.current = undefined;
            const ext = mime.includes("mp4") ? "m4a" : mime.includes("ogg") ? "ogg" : "webm";
            void sendAudio(new File(chunks, "meeting." + ext, { type: mime }));
          };
          current.start(1000);
        } catch (err) {
          stream.getTracks().forEach(track => track.stop());
          throw err;
        }
        setJobId(""); setRecordingStartedAt(Date.now()); setMicrophoneMuted(false); setElapsedSeconds(0);
        setJob({ job_id: "", status: "recording", message: "Recording your microphone" });
        return;
      }
      const result = await api<{ job_id: string }>("/recording/start", postJson({ title, meeting_date: date, stt_engine: stt, llm_provider: llm }));
      setJobId(result.job_id); setLoading(true); setElapsedSeconds(0); setRecordingStartedAt(Date.now()); setMicrophoneMuted(false); setJob({ job_id: result.job_id, status: "recording", message: "Recording microphone and system audio", stage: 1, stage_label: "Capture audio" });
    } catch (err) { setLoading(false); setError(err instanceof Error ? err.message : "Could not start recording."); }
  }
  async function stopRecording() {
    if (recorder.current) { if (recorder.current.state === "recording") recorder.current.stop(); return; }
    setError("");
    try { const result = await api<{ status?: string }>("/recording/stop", { method: "POST" }); setJob(previous => previous ? { ...previous, status: result.status || "stopping", message: "Saving audio and starting processing" } : previous); }
    catch (err) { setError(err instanceof Error ? err.message : "Could not stop recording."); }
  }
  async function toggleMicrophoneMute() {
    if (muteBusy) return;
    const nextMuted = !microphoneMuted;
    if (recorder.current) {
      recorder.current.stream.getAudioTracks().forEach(track => { track.enabled = !nextMuted; });
      setMicrophoneMuted(nextMuted); return;
    }
    setMuteBusy(true); setError("");
    try { const result = await api<{ muted: boolean }>("/recording/mute", postJson({ muted: nextMuted })); setMicrophoneMuted(result.muted); }
    catch (err) { setError(err instanceof Error ? err.message : "Could not change microphone mute state."); }
    finally { setMuteBusy(false); }
  }
  async function uploadAudio(event: FormEvent) {
    event.preventDefault();
    if (audioFile && !loading) await sendAudio(audioFile);
  }
  async function sendAudio(file: File) {
    setAudioFile(file);
    setLoading(true); setError(""); setNotice(""); setJob(undefined); setJobId("");
    setUploadFailure(""); setUpload({ percent: null });
    if (window.matchMedia("(max-width: 760px)").matches) pipelineRef.current?.scrollIntoView({ block: "start" });
    const form = new FormData();
    form.append("file", file); form.append("title", title); form.append("meeting_date", date); form.append("stt_engine", stt); form.append("llm_provider", llm);
    try {
      const result = await uploadWithProgress<{ job_id: string }>("/meetings/upload", form, percent => setUpload({ percent }));
      setJobId(result.job_id);
      setJob({ job_id: result.job_id, status: "queued", message: "Upload received", stage: 1, stage_label: "Audio received" });
      setAudioFile(undefined);
      if (audioInput.current) audioInput.current.value = "";
    } catch (err) {
      setLoading(false);
      setUploadFailure(err instanceof Error ? err.message : "Upload failed.");
    } finally { setUpload(undefined); }
  }
  async function uploadDocument(event: FormEvent) {
    event.preventDefault();
    if (!documentFile || documentBusy) return;
    setError(""); setNotice(""); setDocumentBusy(true);
    const form = new FormData(); form.append("file", documentFile); form.append("department_scope", docScope);
    try {
      const doc = await api<Doc>("/documents/upload", { method: "POST", body: form });
      setNotice("Indexed “" + doc.title + "” into the knowledge library.");
      setDocumentFile(undefined);
      if (documentInput.current) documentInput.current.value = "";
      await refresh();
    } catch (err) { setError(err instanceof Error ? err.message : "Document upload failed."); }
    finally { setDocumentBusy(false); }
  }
  async function deleteMeeting(id: string, meetingTitle: string) {
    if (!window.confirm(`Delete “${meetingTitle}” and remove its files, transcript, vectors, and cited chat turns?`)) return;
    setError(""); setNotice("");
    try {
      await api("/meetings/" + encodeURIComponent(id), { method: "DELETE" });
      if (String(meetingDetail?.meeting_id || "") === id) setMeetingDetail(undefined);
      setNotice(`Deleted “${meetingTitle}” and its indexed meeting data.`);
      await refresh();
    } catch (err) { setError(err instanceof Error ? err.message : "Could not delete this meeting."); }
  }
  async function deleteDocument(id: string, docTitle: string) {
    if (!window.confirm(`Delete “${docTitle}” from the library, disk, and vector index?`)) return;
    setError(""); setNotice("");
    try {
      await api("/documents/" + encodeURIComponent(id), { method: "DELETE" });
      setNotice(`Deleted “${docTitle}” from the library and search index.`);
      await refresh();
    } catch (err) { setError(err instanceof Error ? err.message : "Could not delete this document."); }
  }
  async function openMeeting(id: string) {
    try { setMeetingDetail(await api<Record<string, unknown>>("/meetings/" + encodeURIComponent(id))); }
    catch (err) { setError(err instanceof Error ? err.message : "Could not open transcript."); }
  }

  if (checking) return <div className="loading-page"><Loader2 className="spin" /></div>;
  if (!user) return <LoginPanel role="host" onLogin={setUser} />;
  const recording = job?.status === "recording";
  const active = loading || ["queued", "processing", "stopping"].includes(job?.status || "");
  return <div className="app-shell host-page" data-theme={theme}>
    <Topbar user={user} onLogout={() => signOut(setUser, "host")} />
    <main className="page-wrap">
      <section className="page-heading">
        <div><p className="eyebrow">{user.department} workspace</p><h1>Host Studio</h1><p className="muted">Record or upload a meeting, then follow its progress into the team’s knowledge base.</p></div>
      </section>

      {error && <div className="alert error-alert" role="alert">{error}<button aria-label="Dismiss error" onClick={() => setError("")}><X size={16} /></button></div>}
      {notice && <div className="alert success-alert" role="status">{notice}<button aria-label="Dismiss notice" onClick={() => setNotice("")}><X size={16} /></button></div>}
      <nav className="host-tabs" aria-label="Host workspace">
        <button className={activeTab === "capture" ? "host-tab active" : "host-tab"} aria-pressed={activeTab === "capture"} onClick={() => setActiveTab("capture")}><AudioLines size={18} />Capture meeting</button>
        <button className={activeTab === "meetings" ? "host-tab active" : "host-tab"} aria-pressed={activeTab === "meetings"} onClick={() => setActiveTab("meetings")}><CalendarDays size={18} />Meeting archive <span>{meetings.length}</span></button>
        <button className={activeTab === "documents" ? "host-tab active" : "host-tab"} aria-pressed={activeTab === "documents"} onClick={() => setActiveTab("documents")}><BookOpen size={18} />Documents <span>{docs.length}</span></button>
      </nav>
      <div className="host-grid">
      {activeTab === "capture" && <>
        <section className="panel capture-panel">
          <div className="panel-title-row"><h2>Meeting capture</h2><span className="soft-icon"><Headphones size={19} /></span></div>
          <div className="field-grid">
            <label>Meeting title<input value={title} onChange={e => setTitle(e.target.value)} placeholder="Weekly product sync" /></label>
            <label>Date<input type="date" value={date} onChange={e => setDate(e.target.value)} /></label>
            <label>Speech-to-text<select value={stt} onChange={e => setStt(e.target.value)}><option value="groq">Groq Whisper</option><option value="deepgram">Deepgram Nova</option><option value="azure">Azure Speech</option></select></label>
            <label>Transcript refinement<select value={llm} onChange={e => setLlm(e.target.value)}><option value="azure_openai">Azure OpenAI</option><option value="groq">Groq</option></select></label>
          </div>
          <div className={"record-card " + (recording ? "is-recording" : "")}>
            <div className="record-visual"><span className="record-pulse" /><AudioLines size={24} /></div>
            <div className="record-copy"><strong>{recording ? "Recording in progress" : "Record live audio"}</strong><span>{browserCapture ? (microphoneMuted && recording ? "Microphone muted." : "Capture audio from your browser microphone.") : recording ? microphoneMuted ? "Microphone muted; meeting audio continues to record." : "Microphone and meeting audio are being captured on this computer." : "The Windows recorder captures microphone and meeting audio together."}</span></div>
            
            {recording ? <div className="record-actions"><span className="recording-time"><Clock3 size={16} />{formatDuration(elapsedSeconds)}</span><button className={microphoneMuted ? "button mute-button muted" : "button mute-button"} onClick={toggleMicrophoneMute} disabled={muteBusy} aria-pressed={microphoneMuted} title={microphoneMuted ? "Unmute microphone" : "Mute microphone"}>{microphoneMuted ? <MicOff size={16} /> : <Mic size={16} />}{microphoneMuted ? "Unmute mic" : "Mute mic"}</button><button className="button stop-button" onClick={stopRecording}><span className="stop-square" /> Stop</button></div> : <button className="button primary" disabled={active} onClick={startRecording}><span className="record-dot" /> Start recording</button>}
          </div>
          {recording && !browserCapture && <div className={"mic-meter mic-meter-" + microphoneSignal} role="status" aria-live="polite"><span className="mic-meter-label"><Mic size={14} />Mic input</span><span className="mic-meter-track" role="meter" aria-label="Microphone input level" aria-valuemin={0} aria-valuemax={100} aria-valuenow={Math.round(microphoneLevel * 1000) / 10}><i style={{ width: Math.min(100, microphoneLevel * 2000) + "%" }} /></span><small>{microphoneSignal === "muted" ? "Muted · excluded from recording" : microphoneSignal === "signal" ? "Audio detected" : microphoneSignal === "unavailable" ? "Mic level unavailable" : "Waiting for voice input"}</small></div>}
          <div className="divider-label"><span /> OR PROCESS A RECORDING <span /></div>
          <form className="upload-row" onSubmit={uploadAudio}>
            <label className="file-picker"><Upload size={17} /><span>{audioFile?.name || "Choose an audio file"}</span><input ref={audioInput} type="file" disabled={active} accept=".wav,.mp3,.m4a,.ogg,.flac,.aac,.webm" onChange={e => setAudioFile(e.target.files?.[0])} /></label>
            <button className="button outline" disabled={!audioFile || active}>{upload ? <Loader2 className="spin" size={16} /> : <FileText size={16} />}{upload ? "Uploading…" : "Process file"}</button>
          </form>
          <p className="field-hint">WAV, MP3, M4A, OGG, FLAC, AAC, or WebM</p>
        </section>

      </>}
      {activeTab === "meetings" && <section className="panel archive-panel">
        <div className="panel-title-row list-title"><div><h2>Meeting archive</h2><p className="muted">Search your department’s meetings and open their transcripts.</p></div><span className="count-pill">{meetings.length} records</span></div>
        <div className="archive-toolbar"><label className="archive-search"><Search size={18} /><input value={meetingSearch} onChange={e => setMeetingSearch(e.target.value)} placeholder="Search meeting title or summary" /></label></div>
        {meetings.filter(row => `${row.title} ${row.summary || ""} ${row.date}`.toLowerCase().includes(meetingSearch.toLowerCase())).length === 0 ? <div className="empty-state"><CalendarDays size={24} /><strong>No matching meetings</strong><span>Try another title or date.</span></div> :
          <div className="archive-list">{meetings.filter(row => `${row.title} ${row.summary || ""} ${row.date}`.toLowerCase().includes(meetingSearch.toLowerCase())).map(meeting => <article className="archive-row" key={meeting.meeting_id}>
            <span className="meeting-file-icon"><FileText size={19} /></span><div className="archive-row-copy"><strong>{meeting.title}</strong><span>{meeting.date} · {meeting.has_transcript ? "Transcript available" : "Transcript unavailable"}</span><p>{meeting.summary || "Meeting transcript and report are in the knowledge index."}</p></div>
            <div className="archive-actions"><button className="button outline" onClick={() => openMeeting(meeting.meeting_id)}>Open transcript</button><button className="button danger" onClick={() => deleteMeeting(meeting.meeting_id, meeting.title)}><Trash2 size={17} />Delete</button></div>
          </article>)}</div>}
      </section>}
      {activeTab === "documents" && <section className="panel archive-panel">
        <div className="panel-title-row list-title"><div><h2>Documents</h2><p className="muted">Add reference files to the team’s knowledge base.</p></div><span className="count-pill">{docs.length} indexed</span></div>
        <form className="doc-form archive-upload" onSubmit={uploadDocument}>
          <label className="file-picker doc-picker"><Upload size={19} /><span>{documentFile?.name || "Add a PDF, DOCX, TXT, or MD"}</span><input ref={documentInput} type="file" disabled={documentBusy} accept=".pdf,.docx,.txt,.md" onChange={e => setDocumentFile(e.target.files?.[0])} /></label>
          <div className="doc-controls"><label className="scope-select"><span>Access</span><select value={docScope} onChange={e => setDocScope(e.target.value)}><option>Company-Wide</option><option>{user.department}</option></select></label><button className="button primary" disabled={!documentFile || documentBusy}>{documentBusy ? <Loader2 className="spin" size={17} /> : <Upload size={17} />}{documentBusy ? "Indexing…" : "Index document"}</button></div>
        </form>
        {docs.length === 0 ? <div className="empty-state"><BookOpen size={24} /><strong>No documents indexed yet</strong><span>Upload a reference file above to add it to team chat.</span></div> :
          <div className="document-grid">{docs.map(doc => <article className="document-card" key={doc.doc_id}><div className="document-card-icon"><BookOpen size={20} /></div><div className="document-card-copy"><strong>{doc.title}</strong><span>{doc.filename}</span><small>{doc.department} · {doc.num_chunks} searchable sections · {doc.upload_date}</small>{doc.preview && <p>{doc.preview}</p>}</div><button className="button danger" onClick={() => deleteDocument(doc.doc_id, doc.title)}><Trash2 size={17} />Delete</button></article>)}</div>}
      </section>}
      <aside className="host-context">
        <section className="pipeline-panel panel" ref={pipelineRef} aria-labelledby="pipeline-title"
          data-job-status={uploadFailure ? "failed" : job?.status}>
          <div className="panel-title-row"><h2 id="pipeline-title">Processing</h2><span className="soft-icon"><Activity size={19} /></span></div>
          <div className="pipeline-head" role="status">
            <span className="pipeline-status"><span />{upload ? "Uploading" : uploadFailure ? "Upload failed" : job?.status || (loading ? "Starting" : "Ready")}</span>
            <p>{upload ? upload.percent === 100 ? "Audio sent. Waiting for the server to queue it." : "Sending audio to the server." : uploadFailure || job?.error || job?.message || "Start a recording or select an audio file."}</p>
          </div>
          {upload && <div className="upload-progress">
            <progress aria-label="Audio upload progress" max={100} value={upload.percent ?? undefined} />
            {upload.percent !== null && <span>{upload.percent}%</span>}
          </div>}
          <ol className="pipeline-steps">
            {PIPELINE_STEPS.map(step => {
              const state = upload && step.number === 1 ? "current" : pipelineStepState(job, step.number);
              return <li className={"pipeline-step step-" + state} key={step.number} aria-current={state === "current" ? "step" : undefined}>
                <span className="pipeline-marker" aria-hidden="true">{state === "complete" ? <CheckCircle2 size={18} /> : state === "failed" ? <X size={18} /> : state === "current" ? <Loader2 className="spin" size={16} /> : step.number}</span>
                <div><strong>{step.title}</strong><small>{upload && step.number === 1 ? "Uploading audio" : pipelineStepCaption(job, step.number, step.detail)}</small></div>
              </li>;
            })}
          </ol>
        </section>
        <section className="panel host-library">
          <div className="panel-title-row"><h2>Team library</h2><span className="soft-icon"><BookOpen size={19} /></span></div>
          <div className="library-summary"><div className="summary-stat"><strong>{meetings.length}</strong><span>Meeting records</span></div><div className="summary-stat"><strong>{docs.length}</strong><span>Indexed documents</span></div></div>
          <button className="button outline" onClick={() => setLibraryOpen(true)}><BookOpen size={15} />Browse indexed materials</button>
        </section>
      </aside>
      </div>
    </main>

    {libraryOpen && <div className="modal-backdrop" onClick={() => setLibraryOpen(false)}><section className="modal-card library-modal" onClick={e => e.stopPropagation()}>
      <button className="modal-close" aria-label="Close library" onClick={() => setLibraryOpen(false)}><X size={18} /></button><p className="eyebrow">KNOWLEDGE LIBRARY</p><h2>Indexed materials</h2>
      <div className="library-modal-section"><h3>Meetings</h3>{meetings.length ? meetings.map(row => <div className="library-row" key={row.meeting_id}><FileText size={17} /><span><b>{row.title}</b><small>{row.date} · transcript {row.has_transcript ? "available" : "missing"}</small></span><button className="text-button" onClick={() => openMeeting(row.meeting_id)}>Open</button><button className="text-button danger-text" onClick={() => deleteMeeting(row.meeting_id, row.title)} aria-label={`Delete ${row.title}`}><Trash2 size={16} /></button></div>) : <p className="muted">No meetings indexed yet.</p>}</div>
      <div className="library-modal-section"><h3>Reference documents</h3>{docs.length ? docs.map(doc => <div className="library-row" key={doc.doc_id}><BookOpen size={17} /><span><b>{doc.title}</b><small>{doc.filename} · {doc.department} · {doc.num_chunks} search sections</small></span><button className="text-button danger-text" onClick={() => deleteDocument(doc.doc_id, doc.title)} aria-label={`Delete ${doc.title}`}><Trash2 size={16} /></button></div>) : <p className="muted">No company documents indexed yet.</p>}</div>
    </section></div>}
    {meetingDetail && <div className="modal-backdrop" onClick={() => setMeetingDetail(undefined)}><section className="modal-card transcript-modal" onClick={e => e.stopPropagation()}>
      <button className="modal-close" aria-label="Close transcript" onClick={() => setMeetingDetail(undefined)}><X size={18} /></button><p className="eyebrow">MEETING TRANSCRIPT</p><h2>{String(meetingDetail.title || "Meeting")}</h2><p className="muted">{String(meetingDetail.date || "")} · {String(meetingDetail.meeting_id || "")}</p><div className="transcript-scroll">{String(meetingDetail.transcript || "No transcript file is available.")}</div>
    </section></div>}
  </div>;
}


export default HostPage;
