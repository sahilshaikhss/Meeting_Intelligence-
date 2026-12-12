from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import time
from typing import Any

BASE_DATA_DIR = Path(os.getenv("MEETING_DATA_DIR", r"C:\Meeting_Intelligence\data"))
DEPARTMENTS = ["GenAI", "MLOps", "Solutions", "Product"]
AUDIO_RETENTION_DAYS = float(os.getenv("AUDIO_RETENTION_DAYS", "3.0"))
AUDIO_RETENTION_SECONDS = AUDIO_RETENTION_DAYS * 86400.0
AUDIO_EXTENSIONS = {".wav", ".mp3", ".m4a", ".ogg", ".flac", ".aac", ".webm"}


def _safe_stem(filename: str) -> str:
    stem = Path(filename).stem
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", stem).strip("_")
    return cleaned or "meeting_audio"


def sha256_bytes(data: bytes) -> str:
    h = hashlib.sha256()
    h.update(data)
    return h.hexdigest()


def sha256_file(file_path: str | Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with open(file_path, "rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def ensure_department_dirs(department: str) -> dict[str, Path]:
    dept = (department or "GenAI").strip()
    dirs = {
        "audio": BASE_DATA_DIR / "audio" / dept,
        "raw_transcripts": BASE_DATA_DIR / "raw_transcripts" / dept,
        "llm_transcripts": BASE_DATA_DIR / "transcripts" / "llm" / dept,
        "refined_transcripts": BASE_DATA_DIR / "transcripts" / dept,
        "summaries": BASE_DATA_DIR / "summaries" / dept,
        "registry": BASE_DATA_DIR / "registry",
    }
    for path in dirs.values():
        path.mkdir(parents=True, exist_ok=True)
    return dirs


def _registry_path(department: str) -> Path:
    dirs = ensure_department_dirs(department)
    return dirs["registry"] / f"{department.strip()}_audio_index.json"


def load_audio_registry(department: str) -> dict[str, Any]:
    reg_file = _registry_path(department)
    if not reg_file.exists():
        return {"by_hash": {}, "by_name_size": {}}
    try:
        return json.loads(reg_file.read_text(encoding="utf-8"))
    except Exception:
        return {"by_hash": {}, "by_name_size": {}}


def save_audio_registry(department: str, registry: dict[str, Any]) -> None:
    reg_file = _registry_path(department)
    reg_file.write_text(json.dumps(registry, indent=2, ensure_ascii=False), encoding="utf-8")


def _next_available_audio_path(audio_dir: Path, original_filename: str, file_hash: str) -> Path:
    ext = Path(original_filename).suffix.lower() or ".wav"
    stem = _safe_stem(original_filename)
    target = audio_dir / f"{stem}{ext}"
    counter = 1
    while target.exists() and sha256_file(target) != file_hash:
        target = audio_dir / f"{stem}_{counter}{ext}"
        counter += 1
    return target


def _build_record(
    department: str,
    original_filename: str,
    file_hash: str,
    file_size: int,
    target_audio: Path,
    dirs: dict[str, Path],
    now_ts: float,
) -> dict[str, Any]:
    stem = target_audio.stem
    expires_ts = now_ts + AUDIO_RETENTION_SECONDS
    return {
        "sha256": file_hash,
        "department": department,
        "original_filename": original_filename,
        "size_bytes": file_size,
        "audio_path": str(target_audio),
        "audio_deleted": False,
        "ingested_at": now_ts,
        "ingested_at_iso": datetime.fromtimestamp(now_ts, tz=timezone.utc).isoformat(),
        "expires_at": expires_ts,
        "expires_at_iso": datetime.fromtimestamp(expires_ts, tz=timezone.utc).isoformat(),
        "raw_transcript_txt": str(dirs["raw_transcripts"] / f"{stem}_raw.txt"),
        "raw_transcript_json": str(dirs["raw_transcripts"] / f"{stem}_raw.json"),
        "llm_transcript_txt": str(dirs["llm_transcripts"] / f"{stem}_llm.txt"),
        "llm_transcript_md": str(dirs["llm_transcripts"] / f"{stem}_llm.md"),
        "refined_transcript_txt": str(dirs["refined_transcripts"] / f"{stem}.txt"),
        "summary_report_json": str(dirs["summaries"] / f"{stem}_report.json"),
    }


def _audio_file_matches(path: Path, file_hash: str, file_size: int) -> bool:
    """Returns True only when the stored audio still matches the uploaded file."""
    try:
        return path.is_file() and path.stat().st_size == file_size and sha256_file(path) == file_hash
    except OSError:
        return False


def _restore_audio_record(
    record: dict[str, Any],
    original_filename: str,
    file_hash: str,
    file_size: int,
    dirs: dict[str, Path],
    *,
    source_path: Path | None = None,
    audio_bytes: bytes | None = None,
) -> dict[str, Any]:
    """Recreates a missing or damaged stored copy from the current upload."""
    previous_path = Path(record.get("audio_path") or "")
    desired_name = Path(original_filename).name
    try:
        previous_is_managed = previous_path.resolve().is_relative_to(dirs["audio"].resolve())
    except (OSError, RuntimeError, ValueError):
        previous_is_managed = False

    if (
        previous_is_managed
        and not previous_path.exists()
        and previous_path.name.casefold() == desired_name.casefold()
    ):
        target_audio = previous_path
    else:
        target_audio = _next_available_audio_path(dirs["audio"], desired_name, file_hash)

    target_audio.parent.mkdir(parents=True, exist_ok=True)
    if source_path is not None:
        if source_path.resolve() != target_audio.resolve():
            shutil.copy2(source_path, target_audio)
    elif audio_bytes is not None:
        target_audio.write_bytes(audio_bytes)
    else:
        raise ValueError("A source audio file or byte payload is required to restore audio.")

    now_ts = time.time()
    expires_ts = now_ts + AUDIO_RETENTION_SECONDS
    stem = target_audio.stem
    record.update({
        "sha256": file_hash,
        "size_bytes": file_size,
        "original_filename": desired_name,
        "audio_path": str(target_audio),
        "audio_deleted": False,
        "ingested_at": now_ts,
        "ingested_at_iso": datetime.fromtimestamp(now_ts, tz=timezone.utc).isoformat(),
        "expires_at": expires_ts,
        "expires_at_iso": datetime.fromtimestamp(expires_ts, tz=timezone.utc).isoformat(),
        "raw_transcript_txt": str(dirs["raw_transcripts"] / f"{stem}_raw.txt"),
        "raw_transcript_json": str(dirs["raw_transcripts"] / f"{stem}_raw.json"),
        "llm_transcript_txt": str(dirs["llm_transcripts"] / f"{stem}_llm.txt"),
        "llm_transcript_md": str(dirs["llm_transcripts"] / f"{stem}_llm.md"),
        "refined_transcript_txt": str(dirs["refined_transcripts"] / f"{stem}.txt"),
        "summary_report_json": str(dirs["summaries"] / f"{stem}_report.json"),
    })
    record.pop("deleted_at", None)
    return record

def ingest_or_reuse_audio(
    department: str,
    original_filename: str,
    audio_bytes: bytes,
    auto_cleanup_days: float | None = AUDIO_RETENTION_DAYS,
) -> tuple[dict[str, Any], bool]:
    if auto_cleanup_days is not None:
        cleanup_expired_audio(department=department, max_age_days=auto_cleanup_days)

    dirs = ensure_department_dirs(department)
    registry = load_audio_registry(department)
    desired_name = Path(original_filename).name
    file_hash = sha256_bytes(audio_bytes)
    file_size = len(audio_bytes)

    existing = registry.get("by_hash", {}).get(file_hash)
    if existing:
        existing_audio = Path(existing.get("audio_path") or "")
        if (
            not _audio_file_matches(existing_audio, file_hash, file_size)
            or existing_audio.name.casefold() != desired_name.casefold()
        ):
            existing = _restore_audio_record(
                existing, desired_name, file_hash, file_size, dirs, audio_bytes=audio_bytes
            )
            registry["by_hash"][file_hash] = existing
            registry.setdefault("by_name_size", {})[f"{desired_name}:{file_size}"] = file_hash
            save_audio_registry(department, registry)
            return existing, False

        existing["audio_deleted"] = False
        if "expires_at" not in existing and "ingested_at" in existing:
            existing["expires_at"] = float(existing["ingested_at"]) + AUDIO_RETENTION_SECONDS
        registry["by_hash"][file_hash] = existing
        save_audio_registry(department, registry)
        return existing, True

    target_audio = _next_available_audio_path(dirs["audio"], desired_name, file_hash)
    target_audio.write_bytes(audio_bytes)

    now_ts = time.time()
    record = _build_record(
        department=department,
        original_filename=desired_name,
        file_hash=file_hash,
        file_size=file_size,
        target_audio=target_audio,
        dirs=dirs,
        now_ts=now_ts,
    )
    registry.setdefault("by_hash", {})[file_hash] = record
    registry.setdefault("by_name_size", {})[f"{desired_name}:{file_size}"] = file_hash
    save_audio_registry(department, registry)
    return record, False


def ingest_local_audio_path(
    department: str,
    source_path: str | Path,
    auto_cleanup_days: float | None = AUDIO_RETENTION_DAYS,
    preferred_filename: str | None = None,
) -> tuple[dict[str, Any], bool]:
    if auto_cleanup_days is not None:
        cleanup_expired_audio(department=department, max_age_days=auto_cleanup_days)

    src = Path(os.path.expandvars(os.path.expanduser(str(source_path).strip().strip('"'))))
    if not src.exists() or not src.is_file():
        raise FileNotFoundError(f"Audio file not found: {src}")

    dirs = ensure_department_dirs(department)
    registry = load_audio_registry(department)
    file_hash = sha256_file(src)
    file_size = src.stat().st_size
    desired_name = Path(preferred_filename).name if preferred_filename else src.name
    if not Path(desired_name).suffix:
        desired_name += src.suffix or ".wav"

    existing = registry.get("by_hash", {}).get(file_hash)
    if existing:
        existing_audio = Path(existing.get("audio_path") or "")
        if (
            not _audio_file_matches(existing_audio, file_hash, file_size)
            or existing_audio.name.casefold() != desired_name.casefold()
        ):
            existing = _restore_audio_record(
                existing, desired_name, file_hash, file_size, dirs, source_path=src
            )
            registry["by_hash"][file_hash] = existing
            registry.setdefault("by_name_size", {})[f"{desired_name}:{file_size}"] = file_hash
            save_audio_registry(department, registry)
            return existing, False

        existing["audio_deleted"] = False
        if "expires_at" not in existing and "ingested_at" in existing:
            existing["expires_at"] = float(existing["ingested_at"]) + AUDIO_RETENTION_SECONDS
        registry["by_hash"][file_hash] = existing
        save_audio_registry(department, registry)
        return existing, True

    target_audio = _next_available_audio_path(dirs["audio"], desired_name, file_hash)
    if target_audio.resolve() != src.resolve():
        shutil.copy2(src, target_audio)

    now_ts = time.time()
    record = _build_record(
        department=department,
        original_filename=desired_name,
        file_hash=file_hash,
        file_size=file_size,
        target_audio=target_audio,
        dirs=dirs,
        now_ts=now_ts,
    )
    registry.setdefault("by_hash", {})[file_hash] = record
    registry.setdefault("by_name_size", {})[f"{desired_name}:{file_size}"] = file_hash
    save_audio_registry(department, registry)
    return record, False

def cleanup_expired_audio(
    department: str | None = None,
    max_age_days: float = AUDIO_RETENTION_DAYS,
) -> dict[str, Any]:
    retention_sec = float(max_age_days) * 86400.0
    now_ts = time.time()
    depts = [department.strip()] if department else DEPARTMENTS

    deleted_files: list[str] = []
    freed_bytes = 0

    for dept in depts:
        dirs = ensure_department_dirs(dept)
        registry = load_audio_registry(dept)
        by_hash = registry.get("by_hash", {})
        changed = False
        tracked_paths: set[Path] = set()

        for _, rec in by_hash.items():
            audio_file = Path(rec.get("audio_path", ""))
            if str(audio_file):
                try:
                    tracked_paths.add(audio_file.resolve())
                except OSError:
                    pass

            created_ts = rec.get("ingested_at")
            if created_ts is None and audio_file.exists():
                created_ts = audio_file.stat().st_mtime
                rec["ingested_at"] = created_ts
                rec["expires_at"] = float(created_ts) + retention_sec
                changed = True

            if created_ts is not None and "expires_at" not in rec:
                rec["expires_at"] = float(created_ts) + retention_sec
                changed = True

            if audio_file.exists() and created_ts is not None and (now_ts - float(created_ts)) >= retention_sec:
                try:
                    sz = audio_file.stat().st_size
                    audio_file.unlink()
                    rec["audio_deleted"] = True
                    rec["deleted_at"] = now_ts
                    freed_bytes += sz
                    deleted_files.append(str(audio_file))
                    changed = True
                except OSError:
                    pass
            elif not audio_file.exists() and not rec.get("audio_deleted"):
                rec["audio_deleted"] = True
                changed = True

        for audio_file in dirs["audio"].iterdir():
            if audio_file.is_file() and audio_file.suffix.lower() in AUDIO_EXTENSIONS:
                try:
                    resolved = audio_file.resolve()
                except OSError:
                    resolved = audio_file
                if resolved in tracked_paths:
                    continue
                if (now_ts - audio_file.stat().st_mtime) >= retention_sec:
                    try:
                        sz = audio_file.stat().st_size
                        audio_file.unlink()
                        freed_bytes += sz
                        deleted_files.append(str(audio_file))
                    except OSError:
                        pass

        if changed:
            save_audio_registry(dept, registry)

    return {
        "deleted_count": len(deleted_files),
        "freed_mb": round(freed_bytes / (1024 * 1024), 2),
        "deleted_files": deleted_files,
    }


def save_raw_transcript(
    record: dict[str, Any],
    raw_text: str,
    segments: list[dict[str, Any]] | None = None,
) -> None:
    Path(record["raw_transcript_txt"]).write_text(raw_text or "", encoding="utf-8")
    payload = {
        "department": record.get("department"),
        "audio_path": record.get("audio_path"),
        "sha256": record.get("sha256"),
        "ingested_at": record.get("ingested_at"),
        "expires_at": record.get("expires_at"),
        "raw_text": raw_text or "",
        "segments": segments or [],
    }
    Path(record["raw_transcript_json"]).write_text(
        json.dumps(payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def save_llm_transcript(
    record: dict[str, Any],
    llm_text: str,
    refined_text: str | None = None,
    report_data: dict[str, Any] | None = None,
) -> None:
    Path(record["llm_transcript_txt"]).write_text(llm_text or "", encoding="utf-8")
    Path(record["llm_transcript_md"]).write_text(llm_text or "", encoding="utf-8")
    if refined_text is not None and record.get("refined_transcript_txt"):
        Path(record["refined_transcript_txt"]).write_text(refined_text, encoding="utf-8")
    if report_data is not None and record.get("summary_report_json"):
        Path(record["summary_report_json"]).write_text(
            json.dumps(report_data, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )