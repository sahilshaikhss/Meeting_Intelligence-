from datetime import datetime
import glob
import json
import os
from pathlib import Path
import re
import threading
import time
import numpy as np

BASE_DATA_DIR = Path(os.getenv("MEETING_DATA_DIR", r"C:\Meeting_Intelligence\data"))
CHROMA_DB_DIR = BASE_DATA_DIR / "chroma_db"
DEPARTMENTS = ["GenAI", "MLOps", "Solutions", "Product"]

EMBED_MODEL_NAME = "BAAI/bge-small-en-v1.5"
RERANK_MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L6-v2"

_embed_model = None
_reranker_model = None
_embed_fn_cached = None
_chroma_lock = threading.Lock()
_chroma_client = None
_chroma_collection = None


def _get_embed_model():
    global _embed_model
    if _embed_model is None:
        from sentence_transformers import SentenceTransformer

        _embed_model = SentenceTransformer(EMBED_MODEL_NAME, device="cpu")
    return _embed_model


def _get_reranker_model():
    global _reranker_model
    if _reranker_model is None:
        from sentence_transformers import CrossEncoder

        _reranker_model = CrossEncoder(RERANK_MODEL_NAME, device="cpu")
    return _reranker_model


def _get_chroma_collection(force_refresh: bool = False):
    import chromadb
    from chromadb.utils import embedding_functions

    global _embed_fn_cached, _chroma_client, _chroma_collection

    with _chroma_lock:
        CHROMA_DB_DIR.mkdir(parents=True, exist_ok=True)
        db_path_str = str(CHROMA_DB_DIR)

        if _embed_fn_cached is None:
            class _BatchedSentenceTransformerEmbeddingFunction(
                embedding_functions.SentenceTransformerEmbeddingFunction
            ):
                def __call__(self, input):
                    embeddings = self._model.encode(
                        list(input),
                        batch_size=64,
                        convert_to_numpy=True,
                        normalize_embeddings=self.normalize_embeddings,
                        show_progress_bar=False,
                    )
                    return [np.asarray(embedding, dtype=np.float32) for embedding in embeddings]

            _embed_fn_cached = _BatchedSentenceTransformerEmbeddingFunction(
                model_name=EMBED_MODEL_NAME,
                device="cpu",
            )

        if _chroma_client is None or _chroma_collection is None:
            _chroma_client = chromadb.PersistentClient(path=db_path_str)
            _chroma_collection = _chroma_client.get_or_create_collection(
                name="meeting_transcripts",
                embedding_function=_embed_fn_cached,
                metadata={"hnsw:space": "cosine"},
            )
        elif force_refresh:
            _chroma_collection = _chroma_client.get_or_create_collection(
                name="meeting_transcripts",
                embedding_function=_embed_fn_cached,
                metadata={"hnsw:space": "cosine"},
            )

        return _chroma_collection


def _parse_transcript_file(txt_path: str) -> dict:
    with open(txt_path, "r", encoding="utf-8") as f:
        raw_text = f.read()

    date_match = re.search(r"MEETING DATE\s*:\s*(\d{4}-\d{2}-\d{2})", raw_text)
    time_match = re.search(r"MEETING TIME\s*:\s*([\d:]+)", raw_text)
    title_match = re.search(r"MEETING TITLE\s*:\s*(.+)", raw_text)

    meeting_date = date_match.group(1).strip() if date_match else datetime.now().strftime("%Y-%m-%d")
    meeting_time = time_match.group(1).strip() if time_match else "00:00:00"
    meeting_title = title_match.group(1).strip() if title_match else "Meeting"
    meeting_id = os.path.splitext(os.path.basename(txt_path))[0]

    dialogue_lines = [
        line.strip()
        for line in raw_text.splitlines()
        if line.strip()
        and not line.startswith("===")
        and not line.startswith(("MEETING DATE", "MEETING TIME", "MEETING TITLE", "AUDIO SOURCE"))
    ]

    return {
        "meeting_id": meeting_id,
        "date": meeting_date,
        "time": meeting_time,
        "title": meeting_title,
        "txt_path": os.path.abspath(txt_path),
        "lines": dialogue_lines,
    }


def _load_structured_report(
    meeting_id: str,
    summaries_dir: str | None = None,
    department: str | None = None,
) -> dict:
    candidates: list[Path] = []
    if summaries_dir:
        base_sum = Path(summaries_dir)
        if department:
            candidates.append(base_sum / department / f"{meeting_id}_report.json")
        candidates.append(base_sum / f"{meeting_id}_report.json")

    if department:
        candidates.append(BASE_DATA_DIR / "summaries" / department / f"{meeting_id}_report.json")
    for dept in DEPARTMENTS:
        candidates.append(BASE_DATA_DIR / "summaries" / dept / f"{meeting_id}_report.json")
    candidates.append(BASE_DATA_DIR / "summaries" / f"{meeting_id}_report.json")

    for report_path in candidates:
        if report_path.exists():
            try:
                with open(report_path, "r", encoding="utf-8") as f:
                    return json.load(f)
            except Exception:
                continue
    return {}


def _format_report_chunks(report: dict, parsed: dict, readable_date: str) -> list[str]:
    if not report:
        return []

    sections = []
    summary = (report.get("meeting_summary") or "").strip()
    if summary:
        sections.append(f"Executive Summary: {summary}")

    decisions = report.get("decisions") or []
    if decisions:
        sections.append("Decisions Made:\n" + "\n".join(f"- {d}" for d in decisions))

    blockers = report.get("blockers_and_issues") or []
    if blockers:
        sections.append("Blockers & Issues:\n" + "\n".join(f"- {b}" for b in blockers))

    actions = report.get("action_items") or []
    if actions:
        act_lines = [
            f"- Task: {a.get('task', '')} | Owner: {a.get('owner', 'Unknown')} | Deadline: {a.get('deadline', 'Unknown')}"
            for a in actions
            if isinstance(a, dict)
        ]
        if act_lines:
            sections.append("Action Items:\n" + "\n".join(act_lines))

    discussions = report.get("key_discussions") or []
    if discussions:
        disc_lines = [
            f"- [{d.get('timestamp', '')}] {d.get('speaker', '')} ({d.get('topic', '')}): {d.get('discussion', '')}"
            for d in discussions
            if isinstance(d, dict)
        ]
        if disc_lines:
            sections.append("Key Discussions:\n" + "\n".join(disc_lines))

    if not sections:
        return []

    header = (
        f"Structured Meeting Report | Date: {parsed['date']} ({readable_date}) | "
        f"Title: {parsed['title']}\n"
    )
    joined = "\n\n".join(sections)
    if len(joined) <= 1400:
        return [header + joined]

    mid = len(sections) // 2
    return [
        header + "\n\n".join(sections[:mid]),
        header + "\n\n".join(sections[mid:]),
    ]


def _semantic_chunk_lines(
    lines: list[str],
    similarity_drop_percentile: float = 25.0,
    min_chars: int = 300,
    max_chars: int = 1100,
    overlap_lines: int = 1,
) -> list[str]:
    if not lines:
        return []
    if len(lines) <= 3:
        return ["\n".join(lines)]

    clean_utterances = [re.sub(r"^\[[^\]]+\]\s*", "", line) for line in lines]

    model = _get_embed_model()
    embeddings = model.encode(clean_utterances, normalize_embeddings=True, show_progress_bar=False)

    pair_similarities = [
        float(np.dot(embeddings[i], embeddings[i + 1]))
        for i in range(len(embeddings) - 1)
    ]
    breakpoint_threshold = float(np.percentile(pair_similarities, similarity_drop_percentile))

    chunks = []
    current_lines = [lines[0]]
    current_len = len(lines[0])

    for i in range(1, len(lines)):
        line = lines[i]
        sim_with_prev = pair_similarities[i - 1]
        topic_shifted = (sim_with_prev < breakpoint_threshold) and (current_len >= min_chars)
        exceeded_max = (current_len + len(line)) > max_chars

        if (topic_shifted or exceeded_max) and current_lines:
            chunks.append("\n".join(current_lines))
            current_lines = current_lines[-overlap_lines:] if overlap_lines > 0 else []
            current_len = sum(len(item) for item in current_lines)

        current_lines.append(line)
        current_len += len(line)

    if current_lines:
        chunks.append("\n".join(current_lines))

    return chunks


def delete_meeting_from_index(meeting_id: str) -> None:
    collection = _get_chroma_collection(force_refresh=True)
    collection.delete(where={"meeting_id": meeting_id})
    print(f"[RAG DELETE] Removed vectors for meeting '{meeting_id}'", flush=True)


def index_transcript_file(
    txt_path: str,
    department: str | None = None,
    meeting_date_override: str | None = None,
    summaries_dir: str | None = None,
) -> int:
    if not os.path.exists(txt_path):
        raise FileNotFoundError(f"Transcript file not found: {txt_path}")

    parsed = _parse_transcript_file(txt_path)
    inferred_dept = None
    parent_name = Path(os.path.abspath(txt_path)).parent.name
    if parent_name in DEPARTMENTS:
        inferred_dept = parent_name

    report = _load_structured_report(
        parsed["meeting_id"],
        summaries_dir=summaries_dir,
        department=department or inferred_dept,
    )
    report_meta = report.get("metadata", {}) if isinstance(report, dict) else {}

    resolved_dept = (department or report_meta.get("department") or inferred_dept or "GenAI").strip()
    resolved_date = (meeting_date_override or report_meta.get("meeting_date") or parsed["date"]).strip()
    parsed["date"] = resolved_date

    delete_meeting_from_index(parsed["meeting_id"])

    chunk_started = time.perf_counter()
    print(f"[CHUNKING] Splitting transcript '{os.path.basename(txt_path)}' into semantic sections...", flush=True)
    dialogue_chunks = _semantic_chunk_lines(parsed["lines"])
    print(f"[CHUNKING] Transcript split into {len(dialogue_chunks)} section(s) in {time.perf_counter() - chunk_started:.2f}s", flush=True)
    readable_date = datetime.strptime(resolved_date, "%Y-%m-%d").strftime("%B %d, %Y")
    report_chunks = _format_report_chunks(report, parsed, readable_date)
    print(f"[CHUNKING] Structured report produced {len(report_chunks)} section(s)", flush=True)

    if not dialogue_chunks and not report_chunks:
        print(f"[RAG SKIPPED] No spoken dialogue or report found in {os.path.basename(txt_path)}")
        return 0

    collection = _get_chroma_collection(force_refresh=True)
    docs, metadatas, ids = [], [], []

    for r_idx, r_chunk in enumerate(report_chunks):
        docs.append(r_chunk)
        metadatas.append({
            "source_type": "meeting_report",
            "meeting_id": parsed["meeting_id"],
            "department": resolved_dept,
            "date": resolved_date,
            "readable_date": readable_date,
            "time": parsed["time"],
            "title": parsed["title"],
            "speakers": "Structured Report",
            "txt_path": parsed["txt_path"],
            "chunk_index": -100 + r_idx,
        })
        ids.append(f"{parsed['meeting_id']}_report_{r_idx}")

    for idx, chunk in enumerate(dialogue_chunks):
        if idx == 0 or (idx + 1) % 100 == 0 or idx + 1 == len(dialogue_chunks):
            print(f"[CHUNKING] Preparing transcript chunks {idx + 1}/{len(dialogue_chunks)}", flush=True)
        speakers = sorted(set(re.findall(r"\]\s*([^:]+):", chunk)))
        speakers_str = ", ".join(speakers) if speakers else "Unknown"

        enriched_doc = (
            f"Department: {resolved_dept} | "
            f"Meeting Date: {resolved_date} ({readable_date}) | "
            f"Title: {parsed['title']} | Speakers: {speakers_str}\n"
            f"{chunk}"
        )

        docs.append(enriched_doc)
        metadatas.append({
            "source_type": "meeting_transcript",
            "meeting_id": parsed["meeting_id"],
            "department": resolved_dept,
            "date": resolved_date,
            "readable_date": readable_date,
            "time": parsed["time"],
            "title": parsed["title"],
            "speakers": speakers_str,
            "txt_path": parsed["txt_path"],
            "chunk_index": idx,
        })
        ids.append(f"{parsed['meeting_id']}_chunk_{idx}")

    print(f"[INDEX] Writing {len(docs)} chunks to ChromaDB...", flush=True)
    upsert_started = time.perf_counter()
    collection.upsert(documents=docs, metadatas=metadatas, ids=ids)
    print(f"[INDEX] ChromaDB write finished in {time.perf_counter() - upsert_started:.2f}s", flush=True)
    print(
        f"[RAG INDEXED] '{os.path.basename(txt_path)}' -> "
        f"{len(docs)} chunk(s) ({len(report_chunks)} report, {len(dialogue_chunks)} dialogue) | "
        f"Dept: {resolved_dept} | Date: {resolved_date}", flush=True
    )
    return len(docs)


def index_all_transcripts(transcripts_dir: str | None = None) -> int:
    search_patterns: list[str] = []
    if transcripts_dir:
        base_tx = Path(transcripts_dir)
        search_patterns.extend([
            str(base_tx / "*" / "*.txt"),
            str(base_tx / "*.txt"),
        ])
    else:
        for dept in DEPARTMENTS:
            search_patterns.append(str(BASE_DATA_DIR / "transcripts" / dept / "*.txt"))
        search_patterns.append(str(BASE_DATA_DIR / "transcripts" / "*.txt"))

    txt_files: list[str] = []
    for pat in search_patterns:
        txt_files.extend(glob.glob(pat))
    txt_files = sorted({os.path.abspath(p) for p in txt_files})

    valid_ids = {os.path.splitext(os.path.basename(p))[0] for p in txt_files}

    collection = _get_chroma_collection(force_refresh=True)
    if collection.count() > 0:
        existing = collection.get(include=["metadatas"])
        indexed_ids = {
            m.get("meeting_id")
            for m in (existing.get("metadatas") or [])
            if m and m.get("meeting_id") and m.get("source_type") != "company_doc"
        }
        for stale_id in sorted(indexed_ids - valid_ids):
            delete_meeting_from_index(stale_id)
            print(f"[RAG PRUNED] Removed deleted meeting from ChromaDB: {stale_id}")

    if not txt_files:
        print(f"[RAG INFO] No .txt files found in {transcripts_dir or (BASE_DATA_DIR / 'transcripts')}")
        return 0

    total_chunks = 0
    for path in txt_files:
        parent_dept = Path(path).parent.name
        dept_arg = parent_dept if parent_dept in DEPARTMENTS else None
        total_chunks += index_transcript_file(path, department=dept_arg)

    print(f"\n[RAG COMPLETE] Indexed {len(txt_files)} file(s) ({total_chunks} total chunks) into ChromaDB.")
    return total_chunks


def _extract_date_from_query(query: str) -> str | None:
    iso_match = re.search(r"\b(20\d{2}-\d{2}-\d{2})\b", query)
    if iso_match:
        return iso_match.group(1)

    month_match = re.search(
        r"\b(January|February|March|April|May|June|July|August|September|October|November|December|"
        r"Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)\.?\s+(\d{1,2})(?:st|nd|rd|th)?,?\s+(20\d{2})\b",
        query,
        re.IGNORECASE,
    )
    if month_match:
        month_str, day_str, year_str = month_match.groups()
        for fmt in ("%B %d %Y", "%b %d %Y"):
            try:
                dt = datetime.strptime(f"{month_str.rstrip('.')} {day_str} {year_str}", fmt)
                return dt.strftime("%Y-%m-%d")
            except ValueError:
                continue
    return None


def _build_where_filter(
    target_date: str | None = None,
    department_filter: str | None = None,
    source_type_filter: str | None = None,
    meeting_id: str | None = None,
) -> dict | None:
    clauses = []
    if department_filter and department_filter != "All":
        scope = department_filter if meeting_id else {"$in": [department_filter, "Company-Wide"]}
        clauses.append({"department": scope})
    if meeting_id:
        clauses.append({"meeting_id": meeting_id})
        if not source_type_filter:
            clauses.append({"source_type": {"$in": ["meeting_report", "meeting_transcript"]}})
    if source_type_filter:
        clauses.append({"source_type": source_type_filter})
    if target_date and target_date != "All Dates":
        clauses.append({"date": target_date} if meeting_id else {"$or": [{"date": target_date}, {"date": "Evergreen"}]})
    if not clauses:
        return None
    if len(clauses) == 1:
        return clauses[0]
    return {"$and": clauses}


def retrieve_and_rerank(
    query: str,
    date_filter: str | None = None,
    department_filter: str | None = None,
    initial_k: int = 12,
    top_k: int = 4,
    min_rerank_score: float = 0.05,
    source_type_filter: str | None = None,
    meeting_id: str | None = None,
) -> list[dict]:
    collection = _get_chroma_collection(force_refresh=True)
    total_docs = collection.count()
    if total_docs == 0:
        return []

    explicit_date = date_filter if (date_filter and date_filter != "All Dates") else None
    target_date = explicit_date
    if not target_date and not meeting_id:
        target_date = _extract_date_from_query(query)

    where_clause = _build_where_filter(
        target_date=target_date,
        department_filter=department_filter,
        source_type_filter=source_type_filter,
        meeting_id=meeting_id,
    )

    query_kwargs = {
        "query_texts": [query],
        "n_results": min(initial_k, total_docs),
    }
    if where_clause:
        query_kwargs["where"] = where_clause

    try:
        results = collection.query(**query_kwargs)
    except Exception as err:
        if "Error finding id" in str(err) or "InternalError" in type(err).__name__:
            index_all_transcripts()
            collection = _get_chroma_collection(force_refresh=True)
            total_docs = collection.count()
            if total_docs == 0:
                return []
            query_kwargs["n_results"] = min(initial_k, total_docs)
            results = collection.query(**query_kwargs)
        else:
            raise

    if not meeting_id and not explicit_date and target_date and (not results["documents"] or not results["documents"][0]):
        fallback_where = _build_where_filter(target_date=None, department_filter=department_filter, source_type_filter=source_type_filter)
        fallback_kwargs = {"query_texts": [query], "n_results": min(initial_k, total_docs)}
        if fallback_where:
            fallback_kwargs["where"] = fallback_where
        results = collection.query(**fallback_kwargs)

    if not results["documents"] or not results["documents"][0]:
        return []

    candidates = []
    for doc, meta, dist in zip(results["documents"][0], results["metadatas"][0], results["distances"][0]):
        candidates.append({
            "source_type": meta.get("source_type", "meeting_transcript"),
            "meeting_id": meta["meeting_id"],
            "department": meta.get("department", "GenAI"),
            "date": meta["date"],
            "readable_date": meta.get("readable_date", meta["date"]),
            "title": meta["title"],
            "speakers": meta.get("speakers", ""),
            "txt_path": meta["txt_path"],
            "chunk_index": meta["chunk_index"],
            "vector_similarity": round(1.0 - dist, 3),
            "text": doc,
        })

    reranker = _get_reranker_model()
    pairs = [(query, item["text"]) for item in candidates]
    rerank_scores = reranker.predict(pairs)

    for item, score in zip(candidates, rerank_scores):
        item["rerank_score"] = round(float(score), 4)

    candidates.sort(key=lambda x: x["rerank_score"], reverse=True)
    filtered = [c for c in candidates if c["rerank_score"] >= min_rerank_score][:top_k]

    final_chunks = filtered if filtered else candidates[:top_k]
    final_chunks.sort(key=lambda x: (x["date"], x["meeting_id"], x["chunk_index"]))
    return final_chunks
