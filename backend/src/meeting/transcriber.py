import io
import os
import time
import wave
import json
import shutil
import subprocess
import tempfile
import urllib.request
import urllib.error
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
import numpy as np
from groq import Groq

GROQ_STT_MODEL = "whisper-large-v3"
GROQ_SPLIT_SECONDS = 600.0       # 10 min (~19.2 MB at 16kHz mono, under Groq's 25 MB limit)
DEEPGRAM_SPLIT_SECONDS = 900.0   # 15 min (~28.8 MB at 16kHz mono)
AZURE_SPLIT_SECONDS = 1800.0     # 30 min chunks for connection stability with Azure
MIN_SLICE_RMS = 0.008

HALLUCINATION_PHRASES = {
    "thank you for watching",
    "thanks for watching",
    "please subscribe",
    "subscribe to my channel",
    "transcription by castingwords",
    "subtitles by the amara.org community",
    "thank you",
    "the",
    "you",
}


def _resolve_ffmpeg_exe() -> str | None:
    """Finds ffmpeg on PATH first, then falls back to imageio-ffmpeg's bundled binary."""
    system_ffmpeg = shutil.which("ffmpeg")
    if system_ffmpeg:
        return system_ffmpeg
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def _is_loader_compatible_wav(audio_path: str) -> bool:
    """Checks the PCM format and sample width expected by _load_channels_float32."""
    try:
        with wave.open(audio_path, "rb") as wf:
            return (
                wf.getcomptype() == "NONE"
                and wf.getsampwidth() == 2
                and wf.getnchannels() in (1, 2)
            )
    except (wave.Error, EOFError, OSError):
        return False


def _ensure_wav_for_loader(audio_path: str) -> tuple[str, str | None]:
    """Returns a 16-bit PCM WAV for _load_channels_float32, converting unsupported formats."""
    if _is_loader_compatible_wav(audio_path):
        return audio_path, None

    ffmpeg_bin = _resolve_ffmpeg_exe()
    if not ffmpeg_bin:
        raise RuntimeError(
            f"Input file '{os.path.basename(audio_path)}' is not a supported 16-bit PCM WAV and 'ffmpeg' was not found. "
            "Run 'pip install imageio-ffmpeg' or install ffmpeg on PATH to convert this audio file."
        )

    tmp_fd, tmp_wav = tempfile.mkstemp(suffix=".wav")
    os.close(tmp_fd)
    try:
        subprocess.run(
            [ffmpeg_bin, "-y", "-i", audio_path, "-ac", "2", "-ar", "16000", "-c:a", "pcm_s16le", tmp_wav],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            check=True,
        )
        return tmp_wav, tmp_wav
    except subprocess.CalledProcessError as e:
        if os.path.exists(tmp_wav):
            try:
                os.remove(tmp_wav)
            except OSError:
                pass
        err_tail = (e.stderr or b"").decode("utf-8", errors="ignore")[-300:]
        raise RuntimeError(f"ffmpeg failed to decode '{os.path.basename(audio_path)}': {err_tail}") from e
def _load_channels_float32(wav_path: str) -> tuple[np.ndarray, np.ndarray, int]:
    """Loads a WAV file and returns (left_mic_float32, right_meet_float32, sample_rate)."""
    with wave.open(wav_path, "rb") as wf:
        channels = wf.getnchannels()
        sample_rate = wf.getframerate()
        frames = wf.readframes(wf.getnframes())
        audio_int16 = np.frombuffer(frames, dtype=np.int16)

        if channels == 2:
            stereo = audio_int16.reshape(-1, 2)
            mic_f32 = stereo[:, 0].astype(np.float32) / 32768.0
            meet_f32 = stereo[:, 1].astype(np.float32) / 32768.0
            return mic_f32, meet_f32, sample_rate
        mono_f32 = audio_int16.astype(np.float32) / 32768.0
        return np.array([], dtype=np.float32), mono_f32, sample_rate


def _mono_float32_to_wav_bytes(samples_f32: np.ndarray, sample_rate: int) -> bytes:
    """Encodes a 1D float32 [-1.0, 1.0] array into in-memory mono 16-bit WAV bytes."""
    clipped = np.clip(samples_f32, -1.0, 1.0)
    pcm16 = (clipped * 32767.0).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm16.tobytes())
    return buf.getvalue()


def _encode_audio_for_azure(samples_f32: np.ndarray, sample_rate: int) -> tuple[bytes, str, str]:
    """Encodes audio to compact 48kbps MP3 if ffmpeg is available (~8x smaller upload), else WAV."""
    wav_bytes = _mono_float32_to_wav_bytes(samples_f32, sample_rate)
    ffmpeg_bin = _resolve_ffmpeg_exe()
    if not ffmpeg_bin:
        return wav_bytes, "chunk.wav", "audio/wav"

    tmp_wav = None
    tmp_mp3 = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as wf:
            wf.write(wav_bytes)
            tmp_wav = wf.name
        tmp_mp3 = tmp_wav + ".mp3"
        subprocess.run(
            [ffmpeg_bin, "-y", "-i", tmp_wav, "-ac", "1", "-ar", "16000", "-b:a", "48k", tmp_mp3],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=True,
        )
        with open(tmp_mp3, "rb") as mf:
            return mf.read(), "chunk.mp3", "audio/mpeg"
    except Exception:
        return wav_bytes, "chunk.wav", "audio/wav"
    finally:
        for p in (tmp_wav, tmp_mp3):
            if p and os.path.exists(p):
                try:
                    os.remove(p)
                except OSError:
                    pass


def _is_silent_slice(slice_f32: np.ndarray, rms_threshold: float = MIN_SLICE_RMS) -> bool:
    if len(slice_f32) == 0:
        return True
    rms = float(np.sqrt(np.mean(np.square(slice_f32))))
    return rms < rms_threshold


def _is_hallucination(text: str) -> bool:
    cleaned = text.lower().strip(" .,!?;:-'\"")
    if len(cleaned) <= 3:
        return True
    return cleaned in HALLUCINATION_PHRASES or "castingwords" in cleaned


def _build_multipart_audio_payload(
    audio_bytes: bytes, filename: str, mime_type: str, definition_dict: dict
) -> tuple[bytes, str]:
    """Builds a multipart/form-data body for Azure Speech Fast Transcription REST API."""
    boundary = "----MeetingIntelligenceBoundary7MA4YWxkTrZu0gW"
    def_json = json.dumps(definition_dict, separators=(",", ":"))

    body = io.BytesIO()
    body.write(f"--{boundary}\r\n".encode("utf-8"))
    body.write(f'Content-Disposition: form-data; name="audio"; filename="{filename}"\r\n'.encode("utf-8"))
    body.write(f"Content-Type: {mime_type}\r\n\r\n".encode("utf-8"))
    body.write(audio_bytes)
    body.write(b"\r\n")

    body.write(f"--{boundary}\r\n".encode("utf-8"))
    body.write(b'Content-Disposition: form-data; name="definition"\r\n')
    body.write(b"Content-Type: application/json; charset=utf-8\r\n\r\n")
    body.write(def_json.encode("utf-8"))
    body.write(f"\r\n--{boundary}--\r\n".encode("utf-8"))

    return body.getvalue(), f"multipart/form-data; boundary={boundary}"


def _transcribe_channel_azure(
    speech_key: str,
    speech_region: str,
    custom_endpoint: str,
    channel_f32: np.ndarray,
    sample_rate: int,
    speaker_label: str,
    split_seconds: float = AZURE_SPLIT_SECONDS,
    locales: list[str] | None = None,
) -> list[tuple[float, float, str, str]]:
    """Uses Azure AI Speech Fast Transcription API sequentially with retries."""
    if len(channel_f32) == 0 or _is_silent_slice(channel_f32, rms_threshold=0.002):
        return []

    base_url = custom_endpoint.rstrip("/") if custom_endpoint else f"https://{speech_region}.api.cognitive.microsoft.com"
    url = f"{base_url}/speechtotext/transcriptions:transcribe?api-version=2024-11-15"

    enable_diarization = os.getenv("AZURE_SPEECH_DIARIZE", "false").strip().lower() == "true"
    definition: dict = {
        "locales": locales or ["en-US"],
    }
    if enable_diarization:
        definition["diarization"] = {"enabled": True, "maxSpeakers": 6}

    step_samples = max(1, int(split_seconds * sample_rate))
    total_samples = len(channel_f32)
    tasks = []

    for chunk_idx, start_idx in enumerate(range(0, total_samples, step_samples), start=1):
        end_idx = min(start_idx + step_samples, total_samples)
        slice_f32 = channel_f32[start_idx:end_idx]
        if not _is_silent_slice(slice_f32, rms_threshold=0.002):
            tasks.append((chunk_idx, start_idx / float(sample_rate), end_idx / float(sample_rate), slice_f32))

    if not tasks:
        return []

    total_chunks = len(tasks)

    def _process_chunk(task_item):
        c_idx, win_start, win_end, audio_slice = task_item
        audio_bytes, fname, mime_type = _encode_audio_for_azure(audio_slice, sample_rate)
        size_mb = len(audio_bytes) / (1024 * 1024)
        print(
            f"  -> [Azure Speech] {speaker_label} chunk {c_idx}/{total_chunks} "
            f"({win_start:.0f}s-{win_end:.0f}s, {size_mb:.2f} MB)..."
        )
        payload_bytes, content_type = _build_multipart_audio_payload(audio_bytes, fname, mime_type, definition)

        data = None
        for attempt in range(3):
            req = urllib.request.Request(
                url,
                data=payload_bytes,
                headers={
                    "Ocp-Apim-Subscription-Key": speech_key,
                    "Content-Type": content_type,
                    "Accept": "application/json",
                },
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=240) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                break
            except urllib.error.HTTPError as e:
                err_body = e.read().decode("utf-8", errors="ignore")
                if e.code in (429, 500, 502, 503, 504) and attempt < 2:
                    time.sleep(3.0 * (attempt + 1))
                    continue
                raise RuntimeError(f"Azure Speech API Error ({e.code}): {err_body}") from e
            except (urllib.error.URLError, ConnectionResetError, TimeoutError, OSError) as e:
                if attempt < 2:
                    print(f"     [Retry {attempt + 1}/2] Chunk {c_idx} connection error ({e}), retrying...")
                    time.sleep(3.0 * (attempt + 1))
                    continue
                raise

        chunk_utts: list[tuple[float, float, str, str]] = []
        phrases = (data or {}).get("phrases", [])
        if phrases:
            for p in phrases:
                text = (p.get("text") or "").strip()
                if not text or _is_hallucination(text):
                    continue
                offset_sec = float(p.get("offsetMilliseconds", 0.0)) / 1000.0
                dur_sec = float(p.get("durationMilliseconds", 0.0)) / 1000.0
                spk_num = p.get("speaker")
                label = f"{speaker_label} [SPK-{spk_num}]" if (enable_diarization and spk_num is not None) else speaker_label
                t0 = win_start + offset_sec
                t1 = max(t0, win_start + offset_sec + dur_sec)
                chunk_utts.append((t0, t1, label, text))
        else:
            combined = (data or {}).get("combinedPhrases", [])
            if combined:
                txt = (combined[0].get("text") or "").strip()
                if txt and not _is_hallucination(txt):
                    chunk_utts.append((win_start, win_end, speaker_label, txt))
        return chunk_utts

    utterances_out: list[tuple[float, float, str, str]] = []
    with ThreadPoolExecutor(max_workers=1) as pool:
        futures = [pool.submit(_process_chunk, t) for t in tasks]
        for fut in as_completed(futures):
            utterances_out.extend(fut.result())

    return utterances_out


def _transcribe_channel_deepgram(
    deepgram_key: str,
    channel_f32: np.ndarray,
    sample_rate: int,
    speaker_label: str,
    split_seconds: float = DEEPGRAM_SPLIT_SECONDS,
) -> list[tuple[float, float, str, str]]:
    """Uses Deepgram Nova-3 Cloud API in 15-min chunks."""
    if len(channel_f32) == 0 or _is_silent_slice(channel_f32, rms_threshold=0.002):
        return []

    utterances_out: list[tuple[float, float, str, str]] = []
    step_samples = max(1, int(split_seconds * sample_rate))
    total_samples = len(channel_f32)
    total_chunks = (total_samples + step_samples - 1) // step_samples

    for chunk_idx, start_idx in enumerate(range(0, total_samples, step_samples), start=1):
        end_idx = min(start_idx + step_samples, total_samples)
        slice_f32 = channel_f32[start_idx:end_idx]
        win_start = start_idx / float(sample_rate)

        if _is_silent_slice(slice_f32, rms_threshold=0.002):
            continue

        print(f"  -> [Deepgram] {speaker_label} chunk {chunk_idx}/{total_chunks} ({win_start:.0f}s-{end_idx / sample_rate:.0f}s)...")
        wav_bytes = _mono_float32_to_wav_bytes(slice_f32, sample_rate)
        url = "https://api.deepgram.com/v1/listen?model=nova-3&language=multi&smart_format=true&utterances=true"
        req = urllib.request.Request(
            url,
            data=wav_bytes,
            headers={
                "Authorization": f"Token {deepgram_key}",
                "Content-Type": "audio/wav",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=300) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            err_body = e.read().decode("utf-8", errors="ignore")
            raise RuntimeError(f"Deepgram API Error ({e.code}): {err_body}") from e

        results = payload.get("results", {})
        chunk_utts = results.get("utterances", [])
        if chunk_utts:
            for utt in chunk_utts:
                text = (utt.get("transcript") or "").strip()
                if text and not _is_hallucination(text):
                    utterances_out.append(
                        (
                            win_start + float(utt.get("start", 0.0)),
                            win_start + float(utt.get("end", 0.0)),
                            speaker_label,
                            text,
                        )
                    )
        else:
            channels = results.get("channels", [])
            if channels:
                alt = channels[0].get("alternatives", [{}])[0]
                full_txt = (alt.get("transcript") or "").strip()
                if full_txt and not _is_hallucination(full_txt):
                    utterances_out.append((win_start, end_idx / float(sample_rate), speaker_label, full_txt))

    return utterances_out


def _transcribe_splits_groq(
    client: Groq,
    channel_f32: np.ndarray,
    sample_rate: int,
    speaker_label: str,
    model_name: str = GROQ_STT_MODEL,
    split_seconds: float = GROQ_SPLIT_SECONDS,
) -> list[tuple[float, float, str, str]]:
    """Groq Cloud Whisper in ~20 MB chunks."""
    if len(channel_f32) == 0 or _is_silent_slice(channel_f32, rms_threshold=0.002):
        return []

    utterances: list[tuple[float, float, str, str]] = []
    max_safe_seconds = min(split_seconds, (20 * 1024 * 1024) / float(sample_rate * 2))
    step_samples = max(1, int(max_safe_seconds * sample_rate))
    total_samples = len(channel_f32)
    total_chunks = (total_samples + step_samples - 1) // step_samples

    for chunk_idx, start_idx in enumerate(range(0, total_samples, step_samples), start=1):
        end_idx = min(start_idx + step_samples, total_samples)
        slice_f32 = channel_f32[start_idx:end_idx]
        win_start = start_idx / float(sample_rate)
        win_end = end_idx / float(sample_rate)

        if _is_silent_slice(slice_f32):
            continue

        print(f"  -> [Groq] {speaker_label} chunk {chunk_idx}/{total_chunks} ({win_start:.0f}s-{win_end:.0f}s)...")
        wav_bytes = _mono_float32_to_wav_bytes(slice_f32, sample_rate)
        resp = client.audio.transcriptions.create(
            file=("chunk.wav", wav_bytes),
            model=model_name,
            response_format="verbose_json",
            timestamp_granularities=["segment"],
            temperature=0.0,
        )

        segments = getattr(resp, "segments", None) or []
        if segments:
            for seg in segments:
                no_speech = float(
                    seg.get("no_speech_prob", 0.0)
                    if isinstance(seg, dict)
                    else getattr(seg, "no_speech_prob", 0.0) or 0.0
                )
                text = (
                    seg.get("text") if isinstance(seg, dict) else getattr(seg, "text", "") or ""
                ).strip()

                if not text or no_speech >= 0.55 or _is_hallucination(text):
                    continue

                seg_start = min(
                    win_end,
                    win_start + float(seg.get("start") if isinstance(seg, dict) else getattr(seg, "start", 0.0) or 0.0),
                )
                seg_end = min(
                    win_end,
                    win_start
                    + float(
                        seg.get("end")
                        if isinstance(seg, dict)
                        else getattr(seg, "end", win_end - win_start) or (win_end - win_start)
                    ),
                )
                utterances.append((seg_start, max(seg_start, seg_end), speaker_label, text))

    return utterances


def transcribe_to_txt(
    wav_path: str,
    txt_path: str,
    stt_engine: str = "groq",
    meeting_date: str = None,
    meeting_time: str = None,
    meeting_title: str = "Meeting",
) -> str:
    """
    Converts Stereo/Mono WAV or MP3 into a date-stamped .txt transcript using:
- 'groq': Groq Whisper-large-v3
- 'deepgram': Deepgram Nova-3 Cloud API
- 'azure': Azure AI Speech Fast Transcription API
    """
    os.makedirs(os.path.dirname(txt_path), exist_ok=True)
    t_start = time.perf_counter()

    now = datetime.now()
    meeting_date = meeting_date or now.strftime("%Y-%m-%d")
    meeting_time = meeting_time or now.strftime("%H:%M:%S")
    readable_date = datetime.strptime(meeting_date, "%Y-%m-%d").strftime("%B %d, %Y")

    loader_wav_path, temp_wav_path = _ensure_wav_for_loader(wav_path)
    try:
        mic_audio, meet_audio, sample_rate = _load_channels_float32(loader_wav_path)
    finally:
        if temp_wav_path and os.path.exists(temp_wav_path):
            try:
                os.remove(temp_wav_path)
            except OSError:
                pass

    all_utterances: list[tuple[float, float, str, str]] = []

    selected = (stt_engine or "groq").strip().lower()
    if selected in ("azure", "azure_speech"):
        speech_key = os.getenv("AZURE_SPEECH_KEY", "").strip()
        speech_region = os.getenv("AZURE_SPEECH_REGION", "centralindia").strip()
        custom_endpoint = os.getenv("AZURE_SPEECH_ENDPOINT", "").strip()
        raw_locales = os.getenv("AZURE_SPEECH_LOCALES", "en-US").strip()
        locales = [loc.strip() for loc in raw_locales.split(",") if loc.strip()] or ["en-US"]
        if not speech_key:
            raise ValueError("AZURE_SPEECH_KEY not found in .env file. Add it to use Azure Speech.")
        engine_label = f"Azure AI Speech ({speech_region})"
        print(f"[TRANSCRIBING] Using {engine_label}...")
        all_utterances.extend(
            _transcribe_channel_azure(
                speech_key, speech_region, custom_endpoint, mic_audio, sample_rate, "YOU (HOST)", locales=locales
            )
        )
        all_utterances.extend(
            _transcribe_channel_azure(
                speech_key,
                speech_region,
                custom_endpoint,
                meet_audio,
                sample_rate,
                "MEET PARTICIPANT",
                locales=locales,
            )
        )
    elif selected in ("deepgram", "paid"):
        deepgram_key = os.getenv("DEEPGRAM_API_KEY", "").strip()
        if not deepgram_key:
            raise ValueError("DEEPGRAM_API_KEY not found in .env file. Add it to use Deepgram Nova-3.")
        engine_label = "Deepgram Nova-3 (Multilingual)"
        print(f"[TRANSCRIBING] Using {engine_label}...")
        all_utterances.extend(_transcribe_channel_deepgram(deepgram_key, mic_audio, sample_rate, "YOU (HOST)"))
        all_utterances.extend(_transcribe_channel_deepgram(deepgram_key, meet_audio, sample_rate, "MEET PARTICIPANT"))
    else:
        groq_key = os.getenv("GROQ_API_KEY", "").strip()
        if not groq_key:
            raise ValueError("GROQ_API_KEY not found in .env file.")
        model_name = os.getenv("GROQ_STT_MODEL", GROQ_STT_MODEL)
        engine_label = f"Groq Free ({model_name})"
        client = Groq(api_key=groq_key)
        print(f"[TRANSCRIBING] Using {engine_label}...")
        all_utterances.extend(_transcribe_splits_groq(client, mic_audio, sample_rate, "YOU (HOST)", model_name=model_name))
        all_utterances.extend(
            _transcribe_splits_groq(client, meet_audio, sample_rate, "MEET PARTICIPANT", model_name=model_name)
        )

    stt_seconds = round(time.perf_counter() - t_start, 2)

    header = (
        f"============================================================\n"
        f"MEETING DATE  : {meeting_date} ({readable_date})\n"
        f"MEETING TIME  : {meeting_time}\n"
        f"MEETING TITLE : {meeting_title}\n"
        f"AUDIO SOURCE  : {os.path.basename(wav_path)}\n"
        f"STT ENGINE    : {engine_label} ({stt_seconds}s)\n"
        f"============================================================\n\n"
    )

    all_utterances.sort(key=lambda x: x[0])
    lines = [
        f"[{meeting_date} | {meeting_title} | {start:.1f}s-{end:.1f}s] {spk}: {text}"
        for start, end, spk, text in all_utterances
    ]
    full_transcript = header + "\n".join(lines)

    with open(txt_path, "w", encoding="utf-8") as f:
        f.write(full_transcript)

    print(f"[TRANSCRIPT SAVED] {os.path.abspath(txt_path)} | STT Time: {stt_seconds}s")
    return full_transcript