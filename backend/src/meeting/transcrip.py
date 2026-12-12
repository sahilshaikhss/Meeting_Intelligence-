import gc
import os
import wave
from datetime import datetime
import numpy as np
import torch
from faster_whisper import WhisperModel
from pyannote.audio import Pipeline

ENGLISH_VOCAB_PROMPT = (
    "Indian English technical meeting transcript. Speakers include Sahil from Ahmedabad, "
    "graduated in Artificial Intelligence and Data Science from VPKBIET Baramati, Maharashtra. "
    "Topics include Python, RAG, ChromaDB, FastAPI, LangChain, Azure, and Data Science."
)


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


def _get_speaker_at(start: float, end: float, speaker_turns: list[tuple[float, float, str]]) -> str:
    """Finds which Pyannote speaker had the most overlap with a Whisper segment."""
    mid = (start + end) / 2.0
    best_speaker = "SPEAKER_01"
    best_overlap = 0.0

    for t_start, t_end, spk in speaker_turns:
        overlap = max(0.0, min(end, t_end) - max(start, t_start))
        if overlap > best_overlap:
            best_overlap = overlap
            best_speaker = spk
        elif best_overlap == 0.0 and t_start <= mid <= t_end:
            best_speaker = spk

    return best_speaker


def transcribe_to_txt(
    wav_path: str,
    txt_path: str,
    stt_engine: str = "local",
    meeting_date: str = None,
    meeting_time: str = None,
    meeting_title: str = "Meeting",
    whisper_size: str = "medium",
    cpu_threads: int = 4,
) -> str:
    """Converts Stereo WAV into a speaker-separated, date-stamped .txt transcript using local models."""
    os.makedirs(os.path.dirname(txt_path), exist_ok=True)
    torch.set_num_threads(cpu_threads)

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

    mic_audio, meet_audio, sample_rate = _load_channels_float32(wav_path)
    whisper_model = WhisperModel(whisper_size, device="cpu", compute_type="int8", cpu_threads=cpu_threads)
    all_utterances: list[tuple[float, float, str, str]] = []

    if len(mic_audio) > 0 and float(np.max(np.abs(mic_audio))) > 0.01:
        print("[TRANSCRIBING] Processing Your Microphone channel (YOU) locally...")
        mic_segments, _ = whisper_model.transcribe(
            mic_audio,
            task="transcribe",
            language="en",
            initial_prompt=ENGLISH_VOCAB_PROMPT,
            beam_size=5,
            vad_filter=True,
        )
        for seg in mic_segments:
            text = seg.text.strip()
            if text:
                all_utterances.append((seg.start, seg.end, "YOU (HOST)", text))

    if len(meet_audio) > 0 and float(np.max(np.abs(meet_audio))) > 0.01:
        hf_token = os.getenv("HF_TOKEN")
        speaker_turns: list[tuple[float, float, str]] = []

        if hf_token:
            print("[DIARIZING] Separating Google Meet speakers via Pyannote 3.1 (Local)...")
            diarization_pipeline = Pipeline.from_pretrained(
                "pyannote/speaker-diarization-3.1",
                token=hf_token,
            )
            waveform = torch.from_numpy(meet_audio).unsqueeze(0)
            output = diarization_pipeline({"waveform": waveform, "sample_rate": sample_rate})
            annotation = getattr(output, "speaker_diarization", output)

            spk_map: dict[str, str] = {}
            for turn, _, raw_spk in annotation.itertracks(yield_label=True):
                if raw_spk not in spk_map:
                    spk_map[raw_spk] = f"SPEAKER_{len(spk_map) + 1:02d}"
                speaker_turns.append((turn.start, turn.end, spk_map[raw_spk]))
            del diarization_pipeline
            gc.collect()
            print(f"[DIARIZING] Detected {len(spk_map)} distinct Meet speaker(s).")
        else:
            print("[WARNING] HF_TOKEN not set in .env — labeling all remote voices as SPEAKER_01.")

        print("[TRANSCRIBING] Transcribing Google Meet channel to English locally...")
        meet_segments, _ = whisper_model.transcribe(
            meet_audio,
            task="transcribe",
            language="en",
            initial_prompt=ENGLISH_VOCAB_PROMPT,
            beam_size=5,
            vad_filter=True,
        )
        for seg in meet_segments:
            text = seg.text.strip()
            if text:
                spk = _get_speaker_at(seg.start, seg.end, speaker_turns) if speaker_turns else "SPEAKER_01"
                all_utterances.append((seg.start, seg.end, spk, text))

    del whisper_model
    gc.collect()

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