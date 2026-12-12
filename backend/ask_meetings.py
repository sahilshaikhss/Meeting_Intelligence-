import os
from datetime import datetime
from dotenv import load_dotenv

from src.rag.meeting_memory import index_all_transcripts, retrieve_and_rerank
from src.meeting.summarizer import answer_meeting_query

load_dotenv()


def main():
    print("=== 1. Syncing Transcripts into Local ChromaDB ===")
    index_all_transcripts("data/transcripts")

    print("\n=== 2. Enterprise Meeting Intelligence Copilot (RAG + Groq + Guardrails) ===")
    print("Examples:")
    print("  - 'Give me detailed notes from December 3, 2026 and list any unanswered questions'")
    print("  - 'Who is the student in the meeting and what did they graduate in?'")
    print("Type 'exit' to quit.\n")

    while True:
        query = input("Ask > ").strip()
        if query.lower() in {"exit", "quit"}:
            break
        if not query:
            continue

        try:
            # Stage 1 & 2: Local Semantic Retrieval + Cross-Encoder Reranking
            chunks = retrieve_and_rerank(query, top_k=5)

            # Stage 3: Guardrailed Groq Reasoning
            response = answer_meeting_query(query, chunks)

            print("\n" + "=" * 70)
            print(response)
            print("=" * 70)

            # Save a copy of the generated meeting notes to data/summaries/
            os.makedirs("data/summaries", exist_ok=True)
            stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
            summary_path = f"data/summaries/{stamp}_response.md"
            with open(summary_path, "w", encoding="utf-8") as sf:
                sf.write(f"# Query: {query}\n\n{response}\n")
            print(f"[SAVED RESPONSE] {os.path.abspath(summary_path)}\n")

        except ValueError as ve:
            print(f"\n[BLOCKED / INPUT ERROR] {ve}\n")
        except Exception as e:
            print(f"\n[ERROR] {e}\n")


if __name__ == "__main__":
    main()