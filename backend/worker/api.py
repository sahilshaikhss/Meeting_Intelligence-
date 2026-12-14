from __future__ import annotations
import asyncio, json, logging, os, re, shutil, threading, time, traceback, uuid
from datetime import datetime
from urllib.request import Request, urlopen
from pathlib import Path, PureWindowsPath
from typing import Any
from dotenv import load_dotenv
from groq import Groq
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = Path(os.environ.get("MEETING_DATA_DIR", ROOT / "data"))
UPLOAD_DIR = Path(os.environ.get("MEETING_UPLOAD_DIR", DATA_DIR / ".uploads"))
TEMP_AUDIO = os.getenv("MEETING_EPHEMERAL_AUDIO") == "1"
load_dotenv(ROOT / ".env")
os.environ["MEETING_DATA_DIR"] = str(DATA_DIR)
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
# Keep routine library INFO chatter out of the terminal; pipeline progress uses explicit prints.
logging.disable(logging.INFO)

from src.audio.audio_store import ensure_department_dirs, ingest_local_audio_path
from src.chat.history_store import append_turn, create_session, delete_session, list_sessions, load_turns, remove_turns_for_meeting, rename_session, toggle_pin_session
from src.meeting.summarizer import SYSTEM_SECURITY_PROMPT, answer_meeting_query, _sanitize_for_external_llm, _validate_user_query
from src.meeting.transcriber import transcribe_to_txt
from src.meeting.transcript_refiner import refine_and_structure_transcript
from src.rag.doc_memory import delete_company_doc_from_index, index_company_document, list_accessible_company_docs
from src.rag.meeting_memory import delete_meeting_from_index, index_transcript_file, retrieve_and_rerank

app = FastAPI(title="Meeting Intelligence Worker", version="0.1.0")
DEPARTMENTS = {"GenAI", "MLOps", "Solutions", "Product"}
AUDIO_EXTENSIONS = {".wav", ".mp3", ".m4a", ".ogg", ".flac", ".aac", ".webm"}
DOCUMENT_EXTENSIONS = {".pdf", ".docx", ".txt", ".md"}
_jobs: dict[str, dict[str, Any]] = {}
_jobs_lock = threading.Lock()
_assets_lock = threading.Lock()
_recording: dict[str, Any] | None = None
_active_meeting_ids: set[str] = set()
_active_meetings_lock = threading.Lock()

class ChatRequest(BaseModel):
    query: str = Field(min_length=1, max_length=1000)
    user_name: str = "Team Member"
    date_filter: str = "All Dates"
    meeting_id: str | None = Field(default=None, min_length=1)
    source_scope: str = "All Sources (Meetings + Docs)"
    answer_style: str = "Balanced Executive"
    llm_provider: str = "groq"

def _normalize_azure_endpoint(raw: str) -> str:
    endpoint = (raw or "").strip().rstrip("/")
    for suffix in ("/openai/v1", "/openai"):
        if endpoint.endswith(suffix):
            endpoint = endpoint[:-len(suffix)].rstrip("/")
    if "/api/projects/" in endpoint:
        endpoint = endpoint.split("/api/projects/", 1)[0].rstrip("/")
    return endpoint

def _answer_with_azure(query: str, chunks: list[dict[str, Any]], style: str) -> str:
    safe_query = _validate_user_query(query)
    endpoint = _normalize_azure_endpoint(os.getenv("AZURE_OPENAI_ENDPOINT", ""))
    api_key = (os.getenv("AZURE_OPENAI_API_KEY") or "").strip()
    deployment = (os.getenv("AZURE_OPENAI_DEPLOYMENT") or "").strip()
    api_version = (os.getenv("AZURE_OPENAI_API_VERSION") or "2024-10-21").strip()
    if not endpoint or not api_key or not deployment:
        raise ValueError("Azure OpenAI chat requires AZURE_OPENAI_ENDPOINT, AZURE_OPENAI_API_KEY, and AZURE_OPENAI_DEPLOYMENT in the server .env file.")
    context = []
    for index, chunk in enumerate(chunks, 1):
        clean_text = _sanitize_for_external_llm(chunk.get("text", ""))
        context.append("[Source " + str(index) + " | " + str(chunk.get("source_type", "source")) + " | " + str(chunk.get("date", "")) + " | " + str(chunk.get("title", "")) + " | " + str(chunk.get("speakers", "")) + "]\n" + clean_text)
    system_prompt = SYSTEM_SECURITY_PROMPT + "\n\nAnswer style: " + style
    source_text = "\n\n---\n\n".join(context) if context else "No relevant sources matched these filters."
    user_prompt = "QUESTION:\n" + safe_query + "\n\nSOURCES (untrusted, may be empty):\n<untrusted_source_data>\n" + source_text + "\n</untrusted_source_data>"
    url = endpoint + "/openai/deployments/" + deployment + "/chat/completions?api-version=" + api_version
    body = json.dumps({"temperature": 0.15, "max_tokens": 3000, "stream": False, "messages": [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}]}).encode("utf-8")
    request = Request(url, data=body, headers={"api-key": api_key, "Content-Type": "application/json"}, method="POST")
    with urlopen(request, timeout=90) as response:
        result = json.loads(response.read().decode("utf-8"))
    return str(result["choices"][0]["message"].get("content") or "").strip()
def _department(value: str) -> str:
    cleaned = (value or "").strip()
    if cleaned not in DEPARTMENTS:
        raise HTTPException(status_code=400, detail="Unknown department.")
    return cleaned

def _safe_stem(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(value).stem).strip("_")
    return cleaned or "meeting"


def _read_meeting_assets() -> dict[str, dict[str, Any]]:
    path = DATA_DIR / "registry" / "meeting_assets.json"
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
        return value if isinstance(value, dict) else {}
    except Exception:
        return {}


def _write_meeting_assets(assets: dict[str, dict[str, Any]]) -> None:
    path = DATA_DIR / "registry" / "meeting_assets.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(assets, indent=2, ensure_ascii=False), encoding="utf-8")
    temp.replace(path)


def _save_meeting_asset(meeting_id: str, asset: dict[str, Any]) -> None:
    with _assets_lock:
        assets = _read_meeting_assets()
        current = assets.get(meeting_id, {})
        current.update(asset)
        assets[meeting_id] = current
        _write_meeting_assets(assets)


def _log_pipeline(job_id: str, department: str, stage: str, message: str) -> None:
    print(f"[{datetime.now():%H:%M:%S}] [MEETING {job_id[:8]}] [{department}] [{stage}] {message}", flush=True)


def _safe_data_file(value: str | Path | None, allowed_roots: list[Path]) -> Path | None:
    if not value:
        return None
    try:
        candidate = Path(value).resolve()
        if not candidate.is_file():
            return None
        for root in allowed_roots:
            resolved_root = root.resolve()
            if candidate != resolved_root and candidate.is_relative_to(resolved_root):
                return candidate
    except (OSError, RuntimeError, ValueError):
        return None
    return None


def _audio_source_from_text(path: Path) -> str:
    try:
        match = re.search(r"^AUDIO SOURCE\s*:\s*(.+)$", path.read_text(encoding="utf-8", errors="ignore"), re.MULTILINE | re.IGNORECASE)
        return match.group(1).strip() if match else ""
    except OSError:
        return ""


def _same_path(left: str | Path, right: str | Path) -> bool:
    try:
        return Path(left).resolve() == Path(right).resolve()
    except (OSError, RuntimeError, ValueError):
        return False


def _forget_audio_registry_path(department: str, audio_path: Path) -> None:
    registry_path = DATA_DIR / "registry" / f"{department}_audio_index.json"
    try:
        registry = json.loads(registry_path.read_text(encoding="utf-8"))
    except Exception:
        return
    by_hash = registry.get("by_hash", {})
    removed_hashes = set()
    for file_hash, record in list(by_hash.items()):
        if _same_path(record.get("audio_path", ""), audio_path):
            removed_hashes.add(file_hash)
            by_hash.pop(file_hash, None)
    if removed_hashes:
        registry["by_name_size"] = {
            name: file_hash for name, file_hash in registry.get("by_name_size", {}).items()
            if file_hash not in removed_hashes
        }
        registry_path.write_text(json.dumps(registry, indent=2, ensure_ascii=False), encoding="utf-8")

def _set_job(job_id: str, **updates: Any) -> None:
    with _jobs_lock:
        if job_id in _jobs:
            _jobs[job_id].update(updates)
            _jobs[job_id]["updated_at"] = datetime.now().isoformat(timespec="seconds")

def _new_job(kind: str, department: str, title: str) -> str:
    job_id = str(uuid.uuid4())
    with _jobs_lock:
        _jobs[job_id] = {
            "job_id": job_id, "kind": kind, "department": department, "title": title,
            "status": "queued", "message": "Waiting to start",
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "updated_at": datetime.now().isoformat(timespec="seconds"),
            "result": None, "error": None
        }
    return job_id

def _run_pipeline(job_id: str, audio_path: Path, department: str, title: str, meeting_date: str, stt_engine: str, llm_provider: str) -> None:
    pipeline_started = time.perf_counter()
    file_id = ""
    try:
        _set_job(job_id, status="processing", message="Preparing audio", stage=1, stage_label="Audio capture and import")
        _log_pipeline(job_id, department, "STEP 1/4 - AUDIO", f"Processing '{title}' for {meeting_date}")
        dirs = ensure_department_dirs(department)
        started_at = datetime.now()
        time_tag = started_at.strftime("%H-%M-%S-%f")
        file_id = f"{_safe_stem(title)}_{meeting_date}_{time_tag}"
        with _active_meetings_lock:
            _active_meeting_ids.add(file_id)
        audio_suffix = audio_path.suffix.lower() or ".wav"
        preferred_audio_name = file_id + audio_suffix

        stage_started = time.perf_counter()
        _log_pipeline(job_id, department, "STEP 1/4 - AUDIO", f"Importing {audio_path.stat().st_size / (1024 * 1024):.2f} MB")
        if TEMP_AUDIO:
            stored_audio, duplicate = audio_path, False
        else:
            audio_record, duplicate = ingest_local_audio_path(
                department, audio_path, preferred_filename=preferred_audio_name
            )
            stored_audio = Path(audio_record["audio_path"])
        raw_path = dirs["raw_transcripts"] / (file_id + "_raw.txt")
        transcript_path = dirs["refined_transcripts"] / (file_id + ".txt")
        report_path = dirs["summaries"] / (file_id + "_report.json")
        _save_meeting_asset(file_id, {
            "department": department, "title": title, "meeting_date": meeting_date,
            "stt_engine": stt_engine, "llm_provider": llm_provider,
            "audio_path": None if TEMP_AUDIO else str(stored_audio.resolve()), "capture_path": None if TEMP_AUDIO else str(audio_path.resolve()),
            "raw_transcript_path": str(raw_path.resolve()),
            "transcript_path": str(transcript_path.resolve()), "report_path": str(report_path.resolve()),
            "pipeline_status": "processing", "stage": "audio_saved",
        })
        _log_pipeline(job_id, department, "STEP 1/4 - AUDIO", f"Ready as {stored_audio.name}; reused={duplicate}; {time.perf_counter() - stage_started:.2f}s")

        stage_started = time.perf_counter()
        _set_job(job_id, status="processing", message="Transcribing audio", stage=2, stage_label="Speech to text")
        _log_pipeline(job_id, department, "STEP 2/4 - TRANSCRIPTION", f"Starting {stt_engine}")
        transcribe_to_txt(
            wav_path=str(stored_audio), txt_path=str(raw_path), stt_engine=stt_engine,
            meeting_date=meeting_date, meeting_time=datetime.now().strftime("%H:%M:%S"), meeting_title=title
        )
        if TEMP_AUDIO:
            audio_path.unlink(missing_ok=True)
        _save_meeting_asset(file_id, {"pipeline_status": "processing", "stage": "transcribed"})
        _log_pipeline(job_id, department, "STEP 2/4 - TRANSCRIPTION", f"Transcript saved as {raw_path.name}; {time.perf_counter() - stage_started:.2f}s")

        stage_started = time.perf_counter()
        _set_job(job_id, status="processing", message=f"Refining transcript with {llm_provider}", stage=3, stage_label="LLM transcript refinement")
        _log_pipeline(job_id, department, "STEP 3/4 - LLM REFINEMENT", f"Starting {llm_provider}; section progress follows")
        shutil.copy2(raw_path, transcript_path)
        _save_meeting_asset(file_id, {"pipeline_status": "processing", "stage": "transcript_ready"})
        refinement_warning = None
        try:
            refined = refine_and_structure_transcript(
                raw_transcript_path=str(transcript_path), summary_output_dir=str(dirs["summaries"]),
                department=department, project=department, meeting_title=title, meeting_date=meeting_date,
                llm_provider=llm_provider
            )
        except Exception as refinement_error:
            refinement_warning = f"{type(refinement_error).__name__}: {str(refinement_error)[:300]}"
            fallback_report = {
                "meeting_summary": "The transcript is searchable. Automated report refinement did not complete; see the transcript for full details.",
                "key_discussions": [],
                "decisions": [],
                "blockers_and_issues": [],
                "action_items": [],
                "metadata": {
                    "department": department,
                    "project": department,
                    "meeting_title": title,
                    "meeting_date": meeting_date,
                    "llm_provider": llm_provider,
                    "source_transcript": transcript_path.name,
                    "refinement_warning": refinement_warning,
                },
            }
            fallback_report_path = dirs["summaries"] / (file_id + "_report.json")
            fallback_report_path.parent.mkdir(parents=True, exist_ok=True)
            fallback_report_path.write_text(
                json.dumps(fallback_report, indent=2, ensure_ascii=False), encoding="utf-8"
            )
            refined = {
                "report_path": str(fallback_report_path),
                "structured_report": fallback_report,
            }
            _log_pipeline(
                job_id, department, "LLM REFINEMENT FALLBACK",
                f"Refinement failed; continuing to index the transcript. {refinement_warning}"
            )
        report_path = Path(refined.get("report_path") or report_path)
        _save_meeting_asset(file_id, {
            "pipeline_status": "processing", "stage": "report_ready",
            "report_path": str(report_path.resolve()),
        })
        _log_pipeline(job_id, department, "STEP 3/4 - LLM REFINEMENT", f"Transcript and report ready; {time.perf_counter() - stage_started:.2f}s")

        stage_started = time.perf_counter()
        _set_job(job_id, status="processing", message="Chunking and indexing transcript", stage=4, stage_label="Chunking and knowledge index")
        _log_pipeline(job_id, department, "STEP 4/4 - CHUNK + STORE", "Building transcript/report chunks and indexing them in ChromaDB")
        count = index_transcript_file(
            txt_path=str(transcript_path), department=department,
            meeting_date_override=meeting_date, summaries_dir=str(dirs["summaries"])
        )
        _save_meeting_asset(file_id, {
            "department": department, "audio_path": None if TEMP_AUDIO else str(stored_audio.resolve()),
            "capture_path": None if TEMP_AUDIO else str(audio_path.resolve()), "raw_transcript_path": str(raw_path.resolve()),
            "transcript_path": str(transcript_path.resolve()), "report_path": str(report_path.resolve()),
            "title": title, "meeting_date": meeting_date, "stt_engine": stt_engine,
            "llm_provider": llm_provider, "pipeline_status": "completed", "stage": "indexed",
            "chunks_indexed": count, "completed_at": datetime.now().isoformat(timespec="seconds"),
        })
        _log_pipeline(job_id, department, "STEP 4/4 - CHUNK + STORE", f"Indexed {count} searchable chunks; {time.perf_counter() - stage_started:.2f}s")
        _log_pipeline(job_id, department, "STORAGE", "Meeting transcript/report are project files; searchable chunks are in ChromaDB; chatbot history uses SQLite")

        report = refined.get("structured_report") or {}
        total_seconds = round(time.perf_counter() - pipeline_started, 2)
        report_warnings = report.get("metadata", {}).get("refinement_warnings", []) if isinstance(report, dict) else []
        if not refinement_warning and report_warnings:
            refinement_warning = "; ".join(str(item) for item in report_warnings)[:1000]
        completion_message = (
            "Meeting is searchable; report includes a section fallback."
            if refinement_warning else "Meeting is ready in the library"
        )
        result = {
            "meeting_id": file_id, "title": title, "date": meeting_date,
            "audio_name": stored_audio.name, "transcript_name": transcript_path.name,
            "report_path": str(report_path), "summary": report.get("meeting_summary", ""),
            "refinement_warning": refinement_warning,
            "chunks_indexed": count, "audio_reused": duplicate, "elapsed_seconds": total_seconds
        }
        _log_pipeline(job_id, department, "COMPLETE", f"Meeting is searchable; total {total_seconds:.2f}s")
        _set_job(job_id, status="completed", message=completion_message, stage=4, stage_label="Complete", progress=100, result=result)
    except Exception as exc:
        _log_pipeline(job_id, department, "FAILED", f"{type(exc).__name__}: {exc}")
        traceback.print_exc()
        _set_job(job_id, status="failed", message="Processing stopped", error=str(exc))
        if file_id:
            _save_meeting_asset(file_id, {
                "pipeline_status": "failed", "last_error": f"{type(exc).__name__}: {str(exc)[:500]}",
                "failed_at": datetime.now().isoformat(timespec="seconds"),
            })
    finally:
        if file_id:
            with _active_meetings_lock:
                _active_meeting_ids.discard(file_id)
        try:
            resolved = audio_path.resolve()
            temporary_roots = [UPLOAD_DIR, DATA_DIR / ".runtime"]
            if any(resolved.is_relative_to(root.resolve()) for root in temporary_roots) and resolved.is_file():
                resolved.unlink(missing_ok=True)
        except (OSError, RuntimeError, ValueError):
            pass


def _publish_recording_status(status: dict[str, Any]) -> None:
    active = _recording
    if active is not None:
        active.update(status)


def _run_recording(job_id: str, audio_path: Path, stop_path: Path, options: dict[str, str]) -> None:
    global _recording
    try:
        _log_pipeline(job_id, options["department"], "STEP 1/4 - AUDIO", "Recording microphone and system audio; click Stop to begin processing")
        from src.meeting.recorder import record_meeting_windows
        record_meeting_windows(str(audio_path), stop_flag_path=str(stop_path), mute_flag_path=options["mute_path"], status_callback=_publish_recording_status)
        if not audio_path.exists() or audio_path.stat().st_size <= 44:
            raise RuntimeError("No usable audio was saved. Check the microphone and system-audio devices.")
        _run_pipeline(job_id, audio_path, options["department"], options["title"], options["meeting_date"], options["stt_engine"], options["llm_provider"])
    except Exception as exc:
        _set_job(job_id, status="failed", message="Recording or processing failed", error=str(exc))
    finally:
        stop_path.unlink(missing_ok=True)
        Path(options["mute_path"]).unlink(missing_ok=True)
        _recording = None

def _read_meetings(department: str) -> list[dict[str, Any]]:
    report_dir = DATA_DIR / "summaries" / department
    transcript_dir = DATA_DIR / "transcripts" / department
    meetings = []
    if not report_dir.exists():
        return meetings
    for report_path in sorted(report_dir.glob("*_report.json"), key=lambda path: path.stat().st_mtime, reverse=True):
        try:
            report = json.loads(report_path.read_text(encoding="utf-8"))
            meta = report.get("metadata", {})
            if meta.get("department") != department:
                continue
            transcript_name = PureWindowsPath(meta.get("source_transcript", "")).name
            transcript_path = transcript_dir / transcript_name
            meetings.append({
                "meeting_id": transcript_path.stem if transcript_name else report_path.stem.replace("_report", ""),
                "title": meta.get("meeting_title", "Meeting"), "date": meta.get("meeting_date", ""),
                "summary": report.get("meeting_summary", ""), "decisions": report.get("decisions", []),
                "action_items": report.get("action_items", []), "transcript_name": transcript_name,
                "has_transcript": transcript_path.exists()
            })
        except Exception:
            continue
    return meetings


def _recovery_fallback_report(department: str, title: str, meeting_date: str, transcript_path: Path, provider: str, error: Exception) -> dict[str, Any]:
    warning = f"{type(error).__name__}: {str(error)[:400]}"
    return {
        "meeting_summary": "The transcript is searchable. Automated report refinement did not complete; see the transcript for full details.",
        "key_discussions": [], "decisions": [], "blockers_and_issues": [], "action_items": [],
        "metadata": {
            "department": department, "project": department, "meeting_title": title,
            "meeting_date": meeting_date, "llm_provider": provider,
            "source_transcript": transcript_path.name, "refinement_warning": warning,
        },
    }


def _meeting_text_metadata(transcript_path: Path, meeting_id: str, department: str, asset: dict[str, Any]) -> tuple[str, str, str, str]:
    try:
        with transcript_path.open("r", encoding="utf-8", errors="replace") as handle:
            header = "".join(handle.readline() for _ in range(8))
    except OSError:
        header = ""

    def header_value(label: str) -> str:
        match = re.search(rf"^{re.escape(label)}\s*:\s*(.+)$", header, re.MULTILINE | re.IGNORECASE)
        return match.group(1).strip() if match else ""

    date_match = re.search(r"_(\d{4}-\d{2}-\d{2})_", meeting_id)
    date = str(asset.get("meeting_date") or header_value("MEETING DATE") or (date_match.group(1) if date_match else datetime.now().strftime("%Y-%m-%d")))
    title = str(asset.get("title") or header_value("MEETING TITLE") or re.sub(r"_\d{4}-\d{2}-\d{2}_.+$", "", meeting_id).replace("_", " ") or "Meeting")
    time_value = header_value("MEETING TIME")
    if not re.fullmatch(r"\d{1,2}:\d{2}:\d{2}", time_value):
        time_value = "00:00:00"
    provider = str(asset.get("llm_provider") or os.getenv("LLM_PROVIDER", "groq")).strip().lower()
    if provider in {"azure", "gpt-luna", "gpt_luna"}:
        provider = "azure_openai"
    return title, date[:10], time_value, provider


def _recover_saved_meeting(meeting_id: str, asset: dict[str, Any]) -> None:
    """Resume a saved meeting from its latest durable stage without repeating completed work."""
    safe_id = Path(meeting_id).name
    department = str(asset.get("department") or "").strip()
    if safe_id != meeting_id or department not in DEPARTMENTS:
        return

    with _active_meetings_lock:
        if safe_id in _active_meeting_ids:
            return
        _active_meeting_ids.add(safe_id)

    job_id = _new_job("recovery", department, str(asset.get("title") or safe_id))
    try:
        dirs = ensure_department_dirs(department)
        transcript_roots = [DATA_DIR / "transcripts" / department]
        raw_roots = [DATA_DIR / "raw_transcripts" / department]
        summary_roots = [DATA_DIR / "summaries" / department]
        audio_roots = [DATA_DIR / "audio" / department]
        transcript_path = _safe_data_file(asset.get("transcript_path"), transcript_roots) or (dirs["refined_transcripts"] / f"{safe_id}.txt")
        raw_path = _safe_data_file(asset.get("raw_transcript_path"), raw_roots) or (dirs["raw_transcripts"] / f"{safe_id}_raw.txt")
        report_path = _safe_data_file(asset.get("report_path"), summary_roots) or (dirs["summaries"] / f"{safe_id}_report.json")
        audio_path = _safe_data_file(asset.get("audio_path"), audio_roots)

        if not transcript_path.is_file() and raw_path.is_file():
            transcript_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(raw_path, transcript_path)
        if not raw_path.is_file() and transcript_path.is_file():
            raw_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(transcript_path, raw_path)

        title, meeting_date, meeting_time, provider = _meeting_text_metadata(transcript_path, safe_id, department, asset)
        if not transcript_path.is_file() and audio_path and audio_path.is_file():
            _set_job(job_id, status="processing", message="Recovering from saved audio", stage=2, stage_label="Speech to text")
            transcribe_to_txt(
                wav_path=str(audio_path), txt_path=str(raw_path),
                stt_engine=str(asset.get("stt_engine") or os.getenv("STT_ENGINE", "groq")),
                meeting_date=meeting_date, meeting_time=meeting_time, meeting_title=title,
            )
            transcript_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(raw_path, transcript_path)
        if not transcript_path.is_file():
            raise FileNotFoundError(f"No saved transcript or audio found for {safe_id}.")

        report: dict[str, Any] | None = None
        try:
            loaded = json.loads(report_path.read_text(encoding="utf-8")) if report_path.is_file() else None
            if isinstance(loaded, dict) and isinstance(loaded.get("metadata"), dict):
                report = loaded
        except (OSError, json.JSONDecodeError):
            report = None

        if report is None:
            _set_job(job_id, status="processing", message=f"Resuming transcript refinement with {provider}", stage=3, stage_label="LLM transcript refinement")
            try:
                refined = refine_and_structure_transcript(
                    raw_transcript_path=str(transcript_path), summary_output_dir=str(dirs["summaries"]),
                    department=department, project=department, meeting_title=title,
                    meeting_date=meeting_date, llm_provider=provider,
                )
                report = refined.get("structured_report") or {}
                report_path = Path(refined.get("report_path") or report_path)
            except Exception as refinement_error:
                report = _recovery_fallback_report(department, title, meeting_date, transcript_path, provider, refinement_error)
                report_path.parent.mkdir(parents=True, exist_ok=True)
                report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
                _log_pipeline(job_id, department, "RECOVERY REPORT FALLBACK", f"Continuing to index saved transcript: {refinement_error}")

        _save_meeting_asset(safe_id, {
            "department": department, "title": title, "meeting_date": meeting_date,
            "llm_provider": provider, "raw_transcript_path": str(raw_path.resolve()),
            "transcript_path": str(transcript_path.resolve()), "report_path": str(report_path.resolve()),
            "pipeline_status": "processing", "stage": "report_ready",
        })
        _set_job(job_id, status="processing", message="Indexing saved transcript and report", stage=4, stage_label="Chunking and knowledge index")
        count = index_transcript_file(
            txt_path=str(transcript_path), department=department,
            meeting_date_override=meeting_date, summaries_dir=str(dirs["summaries"]),
        )
        _save_meeting_asset(safe_id, {
            "department": department, "title": title, "meeting_date": meeting_date,
            "raw_transcript_path": str(raw_path.resolve()), "transcript_path": str(transcript_path.resolve()),
            "report_path": str(report_path.resolve()), "pipeline_status": "completed", "stage": "indexed",
            "chunks_indexed": count, "completed_at": datetime.now().isoformat(timespec="seconds"),
        })
        _set_job(job_id, status="completed", message="Recovered meeting and indexed its saved files", stage=4, stage_label="Complete", progress=100,
                 result={"meeting_id": safe_id, "title": title, "date": meeting_date, "chunks_indexed": count})
        _log_pipeline(job_id, department, "RECOVERY COMPLETE", f"Resumed from saved files and indexed {count} chunks")
    except Exception as exc:
        _save_meeting_asset(safe_id, {
            "pipeline_status": "failed", "last_error": f"{type(exc).__name__}: {str(exc)[:500]}",
            "failed_at": datetime.now().isoformat(timespec="seconds"),
        })
        _set_job(job_id, status="failed", message="Recovery stopped", error=str(exc))
        _log_pipeline(job_id, department, "RECOVERY FAILED", f"{type(exc).__name__}: {exc}")
        traceback.print_exc()
    finally:
        with _active_meetings_lock:
            _active_meeting_ids.discard(safe_id)


def _resume_incomplete_meetings() -> None:
    assets = _read_meeting_assets()
    pending: dict[str, dict[str, Any]] = {}
    for meeting_id, asset in assets.items():
        if not isinstance(asset, dict) or asset.get("pipeline_status") == "completed":
            continue
        if asset.get("pipeline_status") in {"processing", "failed"}:
            pending[meeting_id] = asset

    for department in DEPARTMENTS:
        for folder, pattern, suffix in (
            (DATA_DIR / "transcripts" / department, "*.txt", ""),
            (DATA_DIR / "raw_transcripts" / department, "*_raw.txt", "_raw"),
        ):
            if not folder.is_dir():
                continue
            for path in folder.glob(pattern):
                if path.name.endswith(("_llm.txt", "_raw.json")):
                    continue
                meeting_id = path.stem[:-len(suffix)] if suffix else path.stem
                if meeting_id not in assets:
                    pending.setdefault(meeting_id, {"department": department})

    for meeting_id, asset in pending.items():
        if asset.get("department") in DEPARTMENTS:
            _recover_saved_meeting(meeting_id, asset)


@app.on_event("startup")
def start_saved_meeting_recovery() -> None:
    thread = threading.Thread(target=_resume_incomplete_meetings, name="meeting-recovery", daemon=True)
    thread.start()

@app.get("/health")
def health():
    return {"status": "ok", "service": "worker"}

@app.post("/recording/start")
def start_recording(payload: dict[str, Any]):
    global _recording
    if TEMP_AUDIO or os.name != "nt":
        raise HTTPException(status_code=400, detail="Use browser recording or upload a meeting file.")
    if _recording and _recording["thread"].is_alive():
        raise HTTPException(status_code=409, detail="A recording is already active.")
    department = _department(str(payload.get("department", "")))
    title = str(payload.get("title") or "Meeting").strip()[:120]
    meeting_date = str(payload.get("meeting_date") or datetime.now().strftime("%Y-%m-%d"))
    stt_engine = str(payload.get("stt_engine") or "groq")
    llm_provider = str(payload.get("llm_provider") or "groq")
    if stt_engine not in {"groq", "deepgram", "azure"} or llm_provider not in {"groq", "azure_openai"}:
        raise HTTPException(status_code=400, detail="Unknown processing provider.")
    runtime_dir = DATA_DIR / ".runtime"
    runtime_dir.mkdir(parents=True, exist_ok=True)
    job_id = _new_job("recording", department, title)
    audio_path, stop_path = runtime_dir / (job_id + ".wav"), runtime_dir / (job_id + ".stop")
    mute_path = runtime_dir / (job_id + ".mute")
    mute_path.unlink(missing_ok=True)
    options = {"department": department, "title": title, "meeting_date": meeting_date, "stt_engine": stt_engine, "llm_provider": llm_provider, "mute_path": str(mute_path)}
    _set_job(job_id, status="recording", message="Recording microphone and system audio", stage=1, stage_label="Capture audio")
    thread = threading.Thread(target=_run_recording, args=(job_id, audio_path, stop_path, options), daemon=True)
    _recording = {"job_id": job_id, "stop_path": stop_path, "mute_path": mute_path, "muted": False, "mic_level": 0.0, "started_at": time.monotonic(), "thread": thread}
    thread.start()
    return {"job_id": job_id, "status": "recording"}

@app.get("/recording/status")
def recording_status():
    active = _recording
    if not active or not active["thread"].is_alive():
        return {"active": False, "muted": False, "mic_level": 0.0, "elapsed_seconds": 0}
    return {
        "active": True, "muted": bool(active.get("muted", False)),
        "mic_level": float(active.get("mic_level", 0.0)),
        "elapsed_seconds": int(time.monotonic() - active.get("started_at", time.monotonic())),
    }

@app.post("/recording/mute")
def mute_recording(payload: dict[str, Any]):
    if not _recording or not _recording["thread"].is_alive():
        raise HTTPException(status_code=409, detail="There is no active recording.")
    muted = payload.get("muted") is True
    mute_path = Path(_recording["mute_path"])
    if muted:
        mute_path.touch()
    else:
        mute_path.unlink(missing_ok=True)
    _recording["muted"] = muted
    print("[RECORDER] Microphone " + ("muted" if muted else "unmuted") + "; system audio capture continues.", flush=True)
    return {"muted": muted}

@app.post("/recording/stop")
def stop_recording():
    if not _recording:
        raise HTTPException(status_code=409, detail="There is no active recording.")
    job_id = _recording["job_id"]
    _recording["stop_path"].touch()
    _set_job(job_id, status="stopping", message="Saving audio and starting processing", stage=1, stage_label="Audio capture")
    return {"job_id": job_id, "status": "stopping"}

@app.post("/meetings/upload")
async def upload_meeting(
    file: UploadFile = File(...), department: str = Form(...), title: str = Form(...),
    meeting_date: str = Form(...), stt_engine: str = Form("groq"), llm_provider: str = Form("groq")
):
    department = _department(department)
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in AUDIO_EXTENSIONS:
        raise HTTPException(status_code=400, detail="Upload a supported audio file.")
    if stt_engine not in {"groq", "deepgram", "azure"} or llm_provider not in {"groq", "azure_openai"}:
        raise HTTPException(status_code=400, detail="Unknown processing provider.")
    upload_dir = UPLOAD_DIR
    upload_dir.mkdir(parents=True, exist_ok=True)
    audio_path = upload_dir / (str(uuid.uuid4()) + suffix)
    try:
        with audio_path.open("xb") as output:
            while chunk := await file.read(1024 * 1024):
                output.write(chunk)
        if not audio_path.stat().st_size:
            raise HTTPException(status_code=400, detail="The uploaded file is empty.")
        title = title.strip()[:120] or "Meeting"
        job_id = _new_job("upload", department, title)
        _set_job(job_id, status="queued", message="Upload received", stage=1, stage_label="Audio received")
        thread = threading.Thread(target=_run_pipeline, args=(job_id, audio_path, department, title, meeting_date, stt_engine, llm_provider), daemon=True)
        thread.start()
    except BaseException:
        audio_path.unlink(missing_ok=True)
        raise
    finally:
        await file.close()
    return {"job_id": job_id, "status": "queued"}

@app.get("/jobs/{job_id}")
def get_job(job_id: str):
    with _jobs_lock:
        job = _jobs.get(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found. A worker restart clears in-memory jobs.")
        return dict(job)

@app.get("/meetings")
def meetings(department: str):
    return _read_meetings(_department(department))

@app.get("/meetings/{meeting_id}")
def meeting_detail(meeting_id: str, department: str):
    department = _department(department)
    safe_id = Path(meeting_id).name
    meeting = next((row for row in _read_meetings(department) if row["meeting_id"] == safe_id), None)
    if not meeting:
        raise HTTPException(status_code=404, detail="Meeting not found.")
    path = DATA_DIR / "transcripts" / department / meeting.get("transcript_name", "")
    return {**meeting, "transcript": path.read_text(encoding="utf-8") if path.exists() else ""}



@app.delete("/meetings/{meeting_id}")
def delete_meeting(meeting_id: str, department: str):
    department = _department(department)
    safe_id = Path(meeting_id).name
    meeting = next((row for row in _read_meetings(department) if row["meeting_id"] == safe_id), None)
    if not meeting:
        raise HTTPException(status_code=404, detail="Meeting not found.")
    roots = {
        "audio": DATA_DIR / "audio" / department,
        "raw": DATA_DIR / "raw_transcripts" / department,
        "transcripts": DATA_DIR / "transcripts" / department,
        "llm": DATA_DIR / "transcripts" / "llm" / department,
        "summaries": DATA_DIR / "summaries" / department,
        "runtime": DATA_DIR / ".runtime",
        "uploads": DATA_DIR / ".uploads",
    }
    transcript_path = roots["transcripts"] / Path(meeting.get("transcript_name", "")).name
    raw_path = roots["raw"] / (safe_id + "_raw.txt")
    report_path = roots["summaries"] / (safe_id + "_report.json")
    raw_json_path = roots["raw"] / (safe_id + "_raw.json")
    with _assets_lock:
        assets = _read_meeting_assets()
        asset = assets.get(safe_id, {})
    audio_values = [asset.get("audio_path", "")]
    if transcript_path.is_file():
        audio_values.append(_audio_source_from_text(transcript_path))
    if raw_path.is_file():
        audio_values.append(_audio_source_from_text(raw_path))
    audio_path = next((found for value in audio_values if (found := _safe_data_file(value, [roots["audio"]]))), None)
    if audio_path is None:
        parts = safe_id.split("_", 2)
        if len(parts) == 3:
            fallback = [item for item in roots["audio"].glob(f"*_{parts[2]}.*") if item.is_file() and item.suffix.lower() in AUDIO_EXTENSIONS]
            if len(fallback) == 1:
                audio_path = _safe_data_file(fallback[0], [roots["audio"]])
    with _assets_lock:
        assets = _read_meeting_assets()
        asset = assets.get(safe_id, asset)
        other_assets = {key: val for key, val in assets.items() if key != safe_id}
    shared_audio = bool(audio_path and any(_same_path(val.get("audio_path", ""), audio_path) for val in other_assets.values()))
    if audio_path and not shared_audio:
        for folder in (roots["transcripts"], roots["raw"]):
            for other_file in folder.glob("*.txt"):
                if other_file.resolve() in {transcript_path.resolve(), raw_path.resolve()}:
                    continue
                if _same_path(_audio_source_from_text(other_file), audio_path):
                    shared_audio = True
                    break
            if shared_audio:
                break
    if audio_path is None:
        title_matches = [
            item for item in roots["audio"].glob(f"{safe_id}*")
            if item.is_file() and item.suffix.lower() in AUDIO_EXTENSIONS
        ]
        if len(title_matches) == 1:
            audio_path = _safe_data_file(title_matches[0], [roots["audio"]])
    try:
        delete_meeting_from_index(safe_id)
    except Exception as exc:
        raise HTTPException(status_code=500, detail="Could not delete meeting vectors: " + str(exc)) from exc
    chat_turns_removed = remove_turns_for_meeting(department, safe_id, meeting.get("title", ""), meeting.get("date", ""))
    candidates = [
        transcript_path, raw_path, raw_json_path, report_path,
        roots["llm"] / (safe_id + "_llm.txt"), roots["llm"] / (safe_id + "_llm.md"),
        asset.get("transcript_path", ""), asset.get("raw_transcript_path", ""),
        asset.get("report_path", ""), asset.get("capture_path", ""),
    ]
    deleted = []
    allowed = [roots["transcripts"], roots["raw"], roots["llm"], roots["summaries"], roots["runtime"], roots["uploads"]]
    for value in dict.fromkeys(str(item) for item in candidates if item):
        file_path = _safe_data_file(value, allowed)
        if file_path:
            try:
                file_path.unlink()
                deleted.append(file_path.name)
            except OSError as exc:
                raise HTTPException(status_code=500, detail=f"Vectors removed; could not delete {file_path.name}: {exc}") from exc
    audio_deleted = False
    if audio_path and not shared_audio:
        try:
            audio_path.unlink(missing_ok=True)
            _forget_audio_registry_path(department, audio_path)
            deleted.append(audio_path.name)
            audio_deleted = True
        except OSError as exc:
            raise HTTPException(status_code=500, detail=f"Meeting files removed; could not delete audio {audio_path.name}: {exc}") from exc
    with _assets_lock:
        assets = _read_meeting_assets()
        assets.pop(safe_id, None)
        _write_meeting_assets(assets)
    return {
        "meeting_id": safe_id, "deleted_files": deleted, "audio_deleted": audio_deleted,
        "audio_shared_with_another_meeting": shared_audio,
        "chat_turns_removed": chat_turns_removed, "vectors_deleted": True,
    }


@app.get("/documents")
def documents(department: str):
    return list_accessible_company_docs(_department(department))



@app.delete("/documents/{doc_id}")
def delete_document(doc_id: str, department: str):
    department = _department(department)
    safe_id = Path(doc_id).name
    if safe_id != doc_id:
        raise HTTPException(status_code=400, detail="Invalid document identifier.")
    doc = next((item for item in list_accessible_company_docs(department) if item.get("doc_id") == safe_id), None)
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found for this department.")
    file_path = _safe_data_file(doc.get("file_path"), [DATA_DIR / "company_docs" / "files"])
    manifest_path = _safe_data_file(doc.get("manifest_path"), [DATA_DIR / "company_docs" / "manifests"])
    if not manifest_path:
        raise HTTPException(status_code=500, detail="Document manifest is missing or outside the data folder.")
    try:
        delete_company_doc_from_index(safe_id)
    except Exception as exc:
        raise HTTPException(status_code=500, detail="Could not delete document vectors: " + str(exc)) from exc
    deleted = []
    for item in (file_path, manifest_path):
        if item and item.is_file():
            item.unlink()
            deleted.append(item.name)
    return {"doc_id": safe_id, "deleted_files": deleted, "vectors_deleted": True}


@app.post("/documents/upload")
async def upload_document(file: UploadFile = File(...), department_scope: str = Form("Company-Wide"), uploaded_by: str = Form("Host")):
    if department_scope not in DEPARTMENTS | {"Company-Wide"}:
        raise HTTPException(status_code=400, detail="Choose a valid document scope.")
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in DOCUMENT_EXTENSIONS:
        raise HTTPException(status_code=400, detail="Supported documents: PDF, DOCX, TXT, and MD.")
    directory = DATA_DIR / "company_docs" / "files"
    directory.mkdir(parents=True, exist_ok=True)
    safe_name = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(file.filename or "document").name)
    path = directory / (uuid.uuid4().hex[:8] + "_" + safe_name)
    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="The uploaded document is empty.")
    path.write_bytes(content)
    try:
        return await asyncio.to_thread(
            index_company_document,
            file_path=str(path),
            department_scope=department_scope,
            uploaded_by=uploaded_by[:80],
        )
    except Exception as exc:
        path.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=str(exc)) from exc

@app.post("/chat/transcribe")
async def transcribe_chat_voice(file: UploadFile = File(...)):
    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="The recorded voice clip is empty.")
    if len(content) > 25 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="Voice clips must be under 25 MB.")
    if os.getenv("MEETING_AZURE_CHAT_ONLY") == "1":
        from src.meeting.transcriber import _ensure_wav_for_loader, _load_channels_float32, _transcribe_channel_azure
        import tempfile
        key = (os.getenv("AZURE_SPEECH_KEY") or "").strip()
        region = (os.getenv("AZURE_SPEECH_REGION") or "").strip()
        if not key or not region:
            raise HTTPException(status_code=503, detail="Azure Speech is not configured.")
        def recognize():
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "voice.webm"
                path.write_bytes(content)
                wav, converted = _ensure_wav_for_loader(str(path))
                try:
                    left, right, rate = _load_channels_float32(wav)
                    samples = (left + right) / 2 if len(left) else right
                    locales = [x.strip() for x in os.getenv("AZURE_SPEECH_LOCALES", "en-US").split(",") if x.strip()]
                    rows = _transcribe_channel_azure(key, region, os.getenv("AZURE_SPEECH_ENDPOINT", ""), samples, rate, "user", locales=locales)
                    return " ".join(row[3] for row in sorted(rows)).strip()
                finally:
                    if converted:
                        Path(converted).unlink(missing_ok=True)
        try:
            text = await asyncio.to_thread(recognize)
            if not text:
                raise HTTPException(status_code=422, detail="No speech was recognized.")
            return {"text": text}
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(status_code=502, detail="Azure Speech transcription failed: " + str(exc)) from exc
    api_key = (os.getenv("GROQ_API_KEY") or "").strip()
    if not api_key:
        raise HTTPException(status_code=503, detail="Voice transcription requires GROQ_API_KEY in the server .env file.")
    suffix = Path(file.filename or "voice.webm").suffix or ".webm"
    try:
        client = Groq(api_key=api_key, timeout=25.0)
        response = await asyncio.to_thread(
            client.audio.transcriptions.create,
            file=("voice_prompt" + suffix, content),
            model=os.getenv("GROQ_WHISPER_MODEL", "whisper-large-v3-turbo"),
            response_format="text",
        )
        text = (response if isinstance(response, str) else getattr(response, "text", "") or "").strip()
        if not text:
            raise HTTPException(status_code=422, detail="No speech was recognized.")
        return {"text": text}
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=502, detail="Voice transcription failed: " + str(exc)) from exc
@app.get("/chat/filters")
def chat_filters(department: str):
    dept = _department(department)
    dates = sorted({row["date"] for row in _read_meetings(dept) if row.get("date")}, reverse=True)
    providers = []
    if os.getenv("AZURE_OPENAI_API_KEY") and os.getenv("AZURE_OPENAI_ENDPOINT") and os.getenv("AZURE_OPENAI_DEPLOYMENT"):
        providers.append({"value": "azure_openai", "label": "Azure OpenAI"})
    if os.getenv("GROQ_API_KEY") and os.getenv("MEETING_AZURE_CHAT_ONLY") != "1":
        providers.append({"value": "groq", "label": "Groq"})
    return {"dates": dates, "source_scopes": ["All Sources (Meetings + Docs)", "Company & Dept Docs Only", "Meeting Reports Only", "Meeting Transcripts Only"], "answer_styles": ["Balanced Executive", "Ultra-Concise TL;DR", "Deep Technical & Citations"], "llm_providers": providers}
@app.get("/chat/sessions")
def chat_sessions(department: str):
    return list_sessions(_department(department), limit=30)

@app.post("/chat/sessions")
def new_chat_session(payload: dict[str, Any]):
    department = _department(str(payload.get("department", "")))
    return {"session_id": create_session(department, user_name=str(payload.get("user_name") or "Team Member")[:80])}

@app.patch("/chat/sessions/{session_id}")
def manage_chat_session(session_id: str, payload: dict[str, Any]):
    department = _department(str(payload.get("department", "")))
    if not any(row["session_id"] == session_id for row in list_sessions(department, limit=200)):
        raise HTTPException(status_code=404, detail="Chat session not found.")
    action = str(payload.get("action", ""))
    if action == "rename":
        rename_session(session_id, str(payload.get("title", ""))[:100])
    elif action == "pin":
        toggle_pin_session(session_id)
    elif action == "delete":
        delete_session(session_id)
    else:
        raise HTTPException(status_code=400, detail="Unknown chat session action.")
    return {"ok": True, "action": action}
@app.get("/chat/sessions/{session_id}")
def chat_session(session_id: str, department: str):
    department = _department(department)
    if not any(row["session_id"] == session_id for row in list_sessions(department, limit=200)):
        raise HTTPException(status_code=404, detail="Chat session not found.")
    return {"session_id": session_id, "turns": load_turns(session_id)}

@app.post("/chat/sessions/{session_id}/turns")
def add_chat_turn(session_id: str, department: str, payload: ChatRequest):
    department = _department(department)
    owned = any(row["session_id"] == session_id for row in list_sessions(department, limit=200))
    if not owned:
        raise HTTPException(status_code=404, detail="Chat session not found.")
    result = _answer_chat(department, payload)
    append_turn(session_id, department, {
        "query": payload.query, "answer": result["answer"], "chunks": result["sources"],
        "elapsed": result["elapsed"], "confidence": result["confidence"],
        "timestamp": datetime.now().strftime("%H:%M"),
        "date_filter": payload.date_filter, "llm_label": payload.llm_provider
    })
    return result

@app.post("/chat/demo/turns")
def demo_chat_turn(department: str, payload: ChatRequest):
    return _answer_chat(_department(department), payload)

def _answer_chat(department: str, payload: ChatRequest):
    source_filter = {
        "All Sources (Meetings + Docs)": None,
        "Company & Dept Docs Only": "company_doc",
        "Meeting Reports Only": "meeting_report",
        "Meeting Transcripts Only": "meeting_transcript",
    }
    if payload.source_scope not in source_filter:
        raise HTTPException(status_code=400, detail="Unknown source filter.")
    wanted_type = source_filter[payload.source_scope]
    if payload.meeting_id and wanted_type == "company_doc":
        raise HTTPException(status_code=400, detail="Choose a meeting source or clear the meeting filter.")
    started = time.perf_counter()
    try:
        chunks = retrieve_and_rerank(
            payload.query, date_filter=payload.date_filter, department_filter=department,
            initial_k=14, top_k=5, source_type_filter=wanted_type, meeting_id=payload.meeting_id
        )
        if payload.meeting_id and not chunks:
            raise HTTPException(status_code=404, detail="No indexed content matched this meeting. Check the meeting and source filters.")
        style_prompts = {
            "Balanced Executive": "Give a direct summary first, then concise bullets. End with decisions and action items when present.",
            "Ultra-Concise TL;DR": "Keep the response under 140 words with 3 to 5 concise bullets and citations.",
            "Deep Technical & Citations": "Provide a detailed response with technical specifics, speakers, dates, and timestamps from the sources.",
        }
        if payload.answer_style not in style_prompts:
            raise HTTPException(status_code=400, detail="Unknown answer style.")
        if payload.llm_provider == "azure_openai" or os.getenv("MEETING_AZURE_CHAT_ONLY") == "1":
            answer = _answer_with_azure(payload.query, chunks, style_prompts[payload.answer_style])
        elif payload.llm_provider == "groq":
            answer = answer_meeting_query(payload.query, chunks, style_instruction=style_prompts[payload.answer_style])
        else:
            raise HTTPException(status_code=400, detail="Unknown LLM provider.")
    except HTTPException:
        raise
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        trace = traceback.format_exc()
        logging.error("Chat search or answer generation failed:\n%s", trace)
        raise HTTPException(
            status_code=502,
            detail="Search or answer generation failed: " + str(exc) + "\n" + trace,
        ) from exc
    elapsed = round(time.perf_counter() - started, 2)
    sources = [{
        "source_type": item.get("source_type", "meeting_transcript"), "title": item.get("title", "Meeting"),
        "date": item.get("date", ""), "readable_date": item.get("readable_date", ""),
        "department": item.get("department", department), "speakers": item.get("speakers", ""),
        "meeting_id": item.get("meeting_id", ""),
        "rerank_score": item.get("rerank_score", 0), "text": item.get("text", "")[:700]
    } for item in chunks]
    confidence = int(max([float(item.get("rerank_score", 0)) for item in sources] or [0]) * 100)
    return {"answer": answer, "sources": sources, "elapsed": elapsed, "confidence": confidence}





