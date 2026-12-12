import os
import re
import shutil
from pathlib import Path
import argparse
from datetime import datetime
from dotenv import load_dotenv

from src.meeting.recorder import record_meeting_windows
from src.meeting.transcriber import transcribe_to_txt
from src.meeting.transcript_refiner import refine_and_structure_transcript
from src.rag.meeting_memory import index_transcript_file

load_dotenv()


def main():
    parser = argparse.ArgumentParser(description="Record Meeting -> Diarized Transcript -> LLM Refiner -> Semantic RAG Index")
    parser.add_argument("--title", type=str, default="Meeting", help="Optional meeting title")
    parser.add_argument("--department", type=str, default="GenAI", help="Department name (e.g., GenAI, Engineering, HR)")
    parser.add_argument("--project", type=str, default="General", help="Optional project name")
    parser.add_argument("--stt", choices=["free", "paid", "local"], default="free", help="'free' (Groq Whisper), 'paid' (Deepgram), or 'local'")
    parser.add_argument("--audio-file", type=str, default=None, help="Transcribe & index an existing .wav file")
    args = parser.parse_args()

    now = datetime.now()
    date_str = now.strftime("%Y-%m-%d")
    time_str = now.strftime("%H-%M-%S-%f")
    readable_time = now.strftime("%H:%M:%S")
    safe_title = re.sub(r"[^A-Za-z0-9._-]+", "_", args.title.strip()).strip("_") or "Meeting"
    file_id = f"{safe_title}_{date_str}_{time_str}"

    audio_dir = Path("data/audio")
    audio_dir.mkdir(parents=True, exist_ok=True)
    if args.audio_file:
        source_audio = Path(args.audio_file).expanduser()
        if not source_audio.is_file():
            parser.error(f"Audio file not found: {source_audio}")
        audio_suffix = source_audio.suffix.lower() or ".wav"
        target_audio = audio_dir / (file_id + audio_suffix)
        if source_audio.resolve() != target_audio.resolve():
            shutil.copy2(source_audio, target_audio)
    else:
        target_audio = audio_dir / (file_id + ".wav")
    wav_path = str(target_audio)
    txt_path = f"data/transcripts/{file_id}.txt"

    # Step 1: Capture Stereo Audio -> Save .wav
    if not args.audio_file:
        record_meeting_windows(wav_path)

    # Step 2: Convert .wav -> Save Speaker-Diarized English .txt
    transcribe_to_txt(
        wav_path=wav_path,
        txt_path=txt_path,
        stt_engine=args.stt,
        meeting_date=date_str,
        meeting_time=readable_time,
        meeting_title=args.title,
    )

    # Step 3: LLM Post-STT Refinement + Structured JSON Report Extraction
    refine_result = refine_and_structure_transcript(
        raw_transcript_path=txt_path,
        summary_output_dir="data/summaries",
        department=args.department,
        project=args.project,
        meeting_title=args.title,
        meeting_date=date_str,
    )
    report_path = refine_result.get("report_path", "")

    # Step 4: Semantic Chunking + ChromaDB Indexing (now indexes the LLM-cleaned transcript)
    num_chunks = index_transcript_file(txt_path)

    print("\n" + "=" * 60)
    print("COMPLETE — AUDIO, REFINED TRANSCRIPT, REPORT & RAG DB UPDATED:")
    print(f"  1. Audio File        : {os.path.abspath(wav_path)}")
    print(f"  2. Refined Transcript: {os.path.abspath(txt_path)}")
    if report_path:
        print(f"  3. Structured Report : {os.path.abspath(report_path)}")
    print(f"  4. ChromaDB Chunks   : {num_chunks} semantic chunk(s) indexed ({date_str})")
    print("=" * 60)


if __name__ == "__main__":
    main()