import io
import os
import wave
from datetime import datetime
import numpy as np
from groq import Groq

ENGLISH_VOCAB_PROMPT = (
    "Indian English technical meeting transcript. Speakers include Sahil from Ahmedabad, "
    "graduated in Artificial Intelligence and Data Science from VPKBIET Baramati, Maharashtra. "
    "Topics include Python, RAG, ChromaDB, FastAPI, LangChain, Azure, and Data Science."
)

GROQ_STT_MODEL = "whisper-large-v3"
SPLIT_SECONDS = 30.0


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


def _transcribe_30s_splits(
    client: Groq,
    channel_f32: np.ndarray,
    sample_rate: int,
    speaker_label: str,
    model_name: str = GROQ_STT_MODEL,
    split_seconds: float = SPLIT_SECONDS,
) -> list[tuple[float, float, str, str]]:
    """Splits a mono channel into fixed 30-second segments and transcribes each via Groq."""
    if len(channel_f32) == 0 or float(np.max(np.abs(channel_f32))) <= 0.01:
        return []

    utterances: list[tuple[float, float, str, str]] = []
    step_samples = max(1, int(split_seconds * sample_rate))
    total_samples = len(channel_f32)

    for start_idx in range(0, total_samples, step_samples):
        end_idx = min(start_idx + step_samples, total_samples)
        slice_f32 = channel_f32[start_idx:end_idx]
        win_start = start_idx / float(sample_rate)
        win_end = end_idx / float(sample_rate)

        wav_bytes = _mono_float32_to_wav_bytes(slice_f32, sample_rate)
        resp = client.audio.transcriptions.create(
            file=("split_30s.wav", wav_bytes),
            model=model_name,
            language="en",
            prompt=ENGLISH_VOCAB_PROMPT[:800],
            response_format="verbose_json",
            timestamp_granularities=["segment"],
            temperature=0.0,
        )

        segments = getattr(resp, "segments", None) or []
        if segments:
            for seg in segments:
                text = (seg.get("text") if isinstance(seg, dict) else getattr(seg, "text", "") or "").strip()
                if not text:
                    continue
                seg_start = min(
                    win_end,
                    win_start + float(seg.get("start") if isinstance(seg, dict) else getattr(seg, "start", 0.0) or 0.0),
                )
                seg_end = min(
                    win_end,
                    win_start + float(seg.get("end") if isinstance(seg, dict) else getattr(seg, "end", win_end - win_start) or (win_end - win_start)),
                )
                utterances.append((seg_start, max(seg_start, seg_end), speaker_label, text))
        else:
            fallback_text = (getattr(resp, "text", "") or "").strip()
            if fallback_text:
                utterances.append((win_start, win_end, speaker_label, fallback_text))

    return utterances


def transcribe_to_txt(
    wav_path: str,
    txt_path: str,
    stt_engine: str = "free",
    meeting_date: str = None,
    meeting_time: str = None,
    meeting_title: str = "Meeting",
) -> str:
    """Converts Stereo WAV into a date-stamped .txt transcript using 30-second cloud splits."""
    os.makedirs(os.path.dirname(txt_path), exist_ok=True)

    groq_key = os.getenv("GROQ_API_KEY")
    if not groq_key:
        raise ValueError("GROQ_API_KEY not found in .env file.")

    now = datetime.now()
    meeting_date = meeting_date or now.strftime("%Y-%m-%d")
    meeting_time = meeting_time or now.strftime("%H:%M:%S")
    readable_date = datetime.strptime(meeting_date, "%Y-%m-%d").strftime("%B %d, %Y")

    header = (
        f"============================================================\n"
        f"MEETING DATE  : {meeting_date} ({readable_date})\n"
        f"MEETING TIME  : {meeting_time}\n"
        f"MEETING TITLE : {meeting_title}\n"
        f"AUDIO SOURCE  : {os.path.basename(wav_path)}\n"
        f"============================================================\n\n"
    )

    model_name = os.getenv("GROQ_STT_MODEL", GROQ_STT_MODEL)
    client = Groq(api_key=groq_key)

    mic_audio, meet_audio, sample_rate = _load_channels_float32(wav_path)
    all_utterances: list[tuple[float, float, str, str]] = []

    print(f"[TRANSCRIBING] Processing Your Mic channel in 30s splits via Groq ({model_name})...")
    all_utterances.extend(
        _transcribe_30s_splits(client, mic_audio, sample_rate, "YOU (HOST)", model_name=model_name)
    )

    print(f"[TRANSCRIBING] Processing Meet Audio channel in 30s splits via Groq ({model_name})...")
    all_utterances.extend(
        _transcribe_30s_splits(client, meet_audio, sample_rate, "MEET PARTICIPANT", model_name=model_name)
    )

    all_utterances.sort(key=lambda x: x[0])
    lines = [
        f"[{meeting_date} | {meeting_title} | {start:.1f}s-{end:.1f}s] {spk}: {text}"
        for start, end, spk, text in all_utterances
    ]
    full_transcript = header + "\n".join(lines)

    with open(txt_path, "w", encoding="utf-8") as f:
        f.write(full_transcript)

    print(f"[TRANSCRIPT SAVED] {os.path.abspath(txt_path)}")
    return full_transcript