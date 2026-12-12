from datetime import datetime
import glob
import json
import os
from pathlib import Path, PureWindowsPath
import re
import time
from src.rag.meeting_memory import _get_chroma_collection

BASE_DATA_DIR = Path(os.getenv("MEETING_DATA_DIR", r"C:\Meeting_Intelligence\data"))
MANIFESTS_DIR = BASE_DATA_DIR / "company_docs" / "manifests"


def _document_log(stage: str, message: str) -> None:
    print(f"[{datetime.now():%H:%M:%S}] [DOCUMENT] [{stage}] {message}", flush=True)


def _extract_text_from_pdf(file_path: str) -> list[tuple[str, str]]:
    """Extracts (page_label, text) tuples from a PDF file."""
    from pypdf import PdfReader

    reader = PdfReader(file_path)
    pages = []
    total_pages = len(reader.pages)
    _document_log("EXTRACT", f"PDF {os.path.basename(file_path)}: {total_pages} page(s)")
    for idx, page in enumerate(reader.pages, start=1):
        txt = (page.extract_text() or "").strip()
        if txt:
            pages.append((f"Page {idx}", txt))
        if idx % 10 == 0 or idx == total_pages:
            _document_log("EXTRACT", f"PDF pages processed {idx}/{total_pages}")
    return pages


def _extract_text_from_docx(file_path: str) -> list[tuple[str, str]]:
    """Extracts structured paragraphs and tables from a DOCX file."""
    import docx

    document = docx.Document(file_path)
    blocks = []
    for para in document.paragraphs:
        t = para.text.strip()
        if t:
            blocks.append(t)

    for table in document.tables:
        for row in table.rows:
            row_cells = [c.text.strip() for c in row.cells if c.text.strip()]
            if row_cells:
                blocks.append(" | ".join(row_cells))

    full_text = "\n".join(blocks).strip()
    return [("Document Body", full_text)] if full_text else []


def _extract_text_from_plain(file_path: str) -> list[tuple[str, str]]:
    """Extracts text from .txt or .md files."""
    with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
        full_text = f.read().strip()
    return [("Document Body", full_text)] if full_text else []


def _chunk_document_sections(
    sections: list[tuple[str, str]],
    chunk_size: int = 1000,
    overlap: int = 180,
) -> list[tuple[str, str]]:
    """Splits extracted document sections into overlapping chunks preserving section/page labels."""
    chunks = []
    for section_label, text in sections:
        cleaned = re.sub(r"\n{3,}", "\n\n", text).strip()
        if not cleaned:
            continue

        start = 0
        text_len = len(cleaned)
        while start < text_len:
            end = min(start + chunk_size, text_len)
            if end < text_len:
                split_pos = max(cleaned.rfind("\n", start, end), cleaned.rfind(". ", start, end))
                if split_pos > start + (chunk_size // 2):
                    end = split_pos + 1

            piece = cleaned[start:end].strip()
            if piece:
                chunks.append((section_label, piece))

            if end >= text_len:
                break
            start = max(end - overlap, start + 1)

    return chunks


def delete_company_doc_from_index(doc_id: str, *, log: bool = True) -> None:
    """Removes all ChromaDB chunks belonging to a given doc_id."""
    collection = _get_chroma_collection(force_refresh=True)
    collection.delete(where={"meeting_id": doc_id})
    if log:
        print(f"[DOC DELETE] Removed vectors for document '{doc_id}'", flush=True)


def index_company_document(
    file_path: str,
    department_scope: str = "Company-Wide",
    doc_title: str | None = None,
    uploaded_by: str = "Host",
) -> dict:
    """
    Parses a PDF, DOCX, TXT, or MD file, chunks it, stores a metadata manifest in
    data/company_docs/manifests/, and upserts chunks into the shared ChromaDB collection.
    """
    started = time.perf_counter()
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Document not found: {file_path}")

    ext = os.path.splitext(file_path)[1].lower()
    base_name = os.path.basename(file_path)
    doc_id = f"doc_{os.path.splitext(base_name)[0]}"
    resolved_title = (doc_title or os.path.splitext(base_name)[0]).strip()
    upload_date = datetime.now().strftime("%Y-%m-%d")
    _document_log("STEP 1/4 - METADATA", f"file={base_name} | title={resolved_title} | scope={department_scope} | doc_id={doc_id}")

    extract_started = time.perf_counter()
    _document_log("STEP 2/4 - EXTRACTION", f"Reading {ext or 'unknown format'}")
    if ext == ".pdf":
        sections = _extract_text_from_pdf(file_path)
    elif ext == ".docx":
        sections = _extract_text_from_docx(file_path)
    elif ext in (".txt", ".md"):
        sections = _extract_text_from_plain(file_path)
    else:
        raise ValueError(f"Unsupported file type '{ext}'. Allowed: .pdf, .docx, .txt, .md")

    extracted_chars = sum(len(text) for _, text in sections)
    _document_log("STEP 2/4 - EXTRACTION", f"Extracted {len(sections)} section(s), {extracted_chars:,} characters in {time.perf_counter() - extract_started:.2f}s")
    _document_log("STEP 3/4 - CHUNKING", "Splitting extracted sections into searchable passages")
    chunks = _chunk_document_sections(sections)
    if not chunks:
        raise ValueError(f"No readable text could be extracted from '{base_name}'.")

    _document_log("STEP 3/4 - CHUNKING", f"Prepared {len(chunks)} chunk(s) from {len(sections)} section(s)")
    _document_log("STEP 4/4 - CHROMADB", f"Replacing prior index entries and embedding {len(chunks)} chunk(s) in optimized batches of 64")
    delete_company_doc_from_index(doc_id, log=False)

    collection = _get_chroma_collection(force_refresh=True)
    docs, metadatas, ids = [], [], []

    for idx, (section_label, chunk_text) in enumerate(chunks):
        enriched_doc = (
            f"Internal Document: {resolved_title} | Scope: {department_scope} | "
            f"Location: {section_label} | Updated: {upload_date}\n"
            f"{chunk_text}"
        )
        docs.append(enriched_doc)
        metadatas.append({
            "source_type": "company_doc",
            "meeting_id": doc_id,
            "department": department_scope,
            "date": "Evergreen",
            "readable_date": f"{section_label} (Updated {upload_date})",
            "time": "00:00:00",
            "title": resolved_title,
            "speakers": section_label,
            "txt_path": os.path.abspath(file_path),
            "chunk_index": idx,
        })
        ids.append(f"{doc_id}_chunk_{idx}")

    index_started = time.perf_counter()
    collection.upsert(documents=docs, metadatas=metadatas, ids=ids)
    _document_log("STEP 4/4 - CHROMADB", f"Vector embedding and upsert finished in {time.perf_counter() - index_started:.2f}s")

    MANIFESTS_DIR.mkdir(parents=True, exist_ok=True)
    manifest = {
        "doc_id": doc_id,
        "title": resolved_title,
        "filename": base_name,
        "file_path": os.path.abspath(file_path),
        "department": department_scope,
        "uploaded_by": uploaded_by,
        "upload_date": upload_date,
        "num_chunks": len(docs),
        "preview": chunks[0][1][:260] + ("..." if len(chunks[0][1]) > 260 else ""),
    }
    manifest_path = MANIFESTS_DIR / f"{doc_id}.json"
    with open(manifest_path, "w", encoding="utf-8") as mf:
        json.dump(manifest, mf, indent=2, ensure_ascii=False)

    _document_log("COMPLETE", f"indexed={base_name} | chunks={len(docs)} | scope={department_scope} | title={resolved_title} | manifest={manifest_path.name} | total={time.perf_counter() - started:.2f}s")
    return manifest


def list_accessible_company_docs(department: str) -> list[dict]:
    """
    Returns all Company-Wide documents PLUS documents scoped specifically to `department`.
    """
    docs = []
    seen_paths: set[str] = set()
    candidates = glob.glob(str(MANIFESTS_DIR / "*.json")) + glob.glob("data/company_docs/manifests/*.json")

    for m_path in sorted(candidates, reverse=True):
        abs_p = os.path.abspath(m_path)
        if abs_p in seen_paths:
            continue
        seen_paths.add(abs_p)
        try:
            with open(abs_p, "r", encoding="utf-8") as f:
                data = json.load(f)
            if data.get("department") in ("Company-Wide", department):
                if data.get("file_path"):
                    filename = PureWindowsPath(data["file_path"]).name
                    local_file = BASE_DATA_DIR / "company_docs" / "files" / filename
                    if local_file.is_file():
                        data["file_path"] = str(local_file)
                data["manifest_path"] = abs_p
                docs.append(data)
        except Exception:
            continue
    return docs
