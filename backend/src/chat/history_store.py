import json
import os
from pathlib import Path
import sqlite3
import time
from typing import Any
import uuid

BASE_DATA_DIR = Path(os.getenv("MEETING_DATA_DIR", r"C:\Meeting_Intelligence\data"))
DEPARTMENTS = ["GenAI", "MLOps", "Solutions", "Product"]
LEGACY_DB_PATH = BASE_DATA_DIR / "chat_history.db"


def _clean_dept(department: str | None) -> str:
    dept = (department or DEPARTMENTS[0]).strip()
    return dept or DEPARTMENTS[0]


def _dept_db_path(department: str) -> Path:
    dept = _clean_dept(department)
    dept_dir = BASE_DATA_DIR / "chat_history" / dept
    dept_dir.mkdir(parents=True, exist_ok=True)
    return dept_dir / "chat_history.db"


def _connect(department: str) -> sqlite3.Connection:
    db_path = _dept_db_path(department)
    conn = sqlite3.connect(str(db_path), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def _ensure_schema(conn: sqlite3.Connection) -> None:
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS sessions (
            session_id TEXT PRIMARY KEY,
            department TEXT NOT NULL,
            user_name TEXT NOT NULL,
            title TEXT NOT NULL,
            is_pinned INTEGER NOT NULL DEFAULT 0,
            created_at REAL NOT NULL,
            updated_at REAL NOT NULL
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS turns (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT NOT NULL,
            department TEXT NOT NULL,
            query TEXT NOT NULL,
            answer TEXT NOT NULL,
            chunks_json TEXT NOT NULL,
            elapsed REAL NOT NULL DEFAULT 0.0,
            confidence INTEGER NOT NULL DEFAULT 0,
            timestamp_label TEXT NOT NULL DEFAULT '',
            date_filter TEXT NOT NULL DEFAULT 'All Dates',
            llm_label TEXT NOT NULL DEFAULT '',
            rating INTEGER NOT NULL DEFAULT 0,
            created_at REAL NOT NULL
        )
        """
    )
    conn.commit()


def init_db(department: str | None = None) -> None:
    targets = [_clean_dept(department)] if department else DEPARTMENTS
    for dept in targets:
        with _connect(dept) as conn:
            _ensure_schema(conn)


def _find_session_dept(session_id: str) -> str:
    for dept in DEPARTMENTS:
        with _connect(dept) as conn:
            _ensure_schema(conn)
            row = conn.execute(
                "SELECT department FROM sessions WHERE session_id = ?",
                (session_id,),
            ).fetchone()
            if row:
                return row["department"]
    return DEPARTMENTS[0]


def create_session(department: str, user_name: str = "Team Member", title: str = "New Chat") -> str:
    dept = _clean_dept(department)
    init_db(dept)
    sid = str(uuid.uuid4())
    now = time.time()
    with _connect(dept) as conn:
        _ensure_schema(conn)
        conn.execute(
            """
            INSERT INTO sessions (session_id, department, user_name, title, is_pinned, created_at, updated_at)
            VALUES (?, ?, ?, ?, 0, ?, ?)
            """,
            (sid, dept, user_name, title, now, now),
        )
        conn.commit()
    return sid


def rename_session(session_id: str, new_title: str) -> None:
    clean = (new_title or "").strip() or "Untitled Chat"
    dept = _find_session_dept(session_id)
    with _connect(dept) as conn:
        _ensure_schema(conn)
        conn.execute(
            "UPDATE sessions SET title = ?, updated_at = ? WHERE session_id = ?",
            (clean, time.time(), session_id),
        )
        conn.commit()


def toggle_pin_session(session_id: str) -> None:
    dept = _find_session_dept(session_id)
    with _connect(dept) as conn:
        _ensure_schema(conn)
        row = conn.execute(
            "SELECT is_pinned FROM sessions WHERE session_id = ?",
            (session_id,),
        ).fetchone()
        if row:
            new_val = 0 if row["is_pinned"] else 1
            conn.execute(
                "UPDATE sessions SET is_pinned = ?, updated_at = ? WHERE session_id = ?",
                (new_val, time.time(), session_id),
            )
            conn.commit()


def list_sessions(department: str, limit: int = 30) -> list[dict[str, Any]]:
    dept = _clean_dept(department)
    init_db(dept)
    with _connect(dept) as conn:
        _ensure_schema(conn)
        rows = conn.execute(
            """
            SELECT session_id, department, user_name, title, is_pinned, created_at, updated_at
            FROM sessions
            WHERE department = ?
            ORDER BY is_pinned DESC, updated_at DESC
            LIMIT ?
            """,
            (dept, limit),
        ).fetchall()
    return [dict(r) for r in rows]


def load_turns(session_id: str) -> list[dict[str, Any]]:
    dept = _find_session_dept(session_id)
    with _connect(dept) as conn:
        _ensure_schema(conn)
        rows = conn.execute(
            """
            SELECT id, session_id, department, query, answer, chunks_json, elapsed,
                   confidence, timestamp_label, date_filter, llm_label, rating
            FROM turns
            WHERE session_id = ?
            ORDER BY id ASC
            """,
            (session_id,),
        ).fetchall()
    result = []
    for r in rows:
        try:
            chunks = json.loads(r["chunks_json"] or "[]")
        except Exception:
            chunks = []
        result.append(
            {
                "id": r["id"],
                "session_id": r["session_id"],
                "department": r["department"],
                "query": r["query"],
                "answer": r["answer"],
                "chunks": chunks,
                "elapsed": r["elapsed"],
                "confidence": r["confidence"],
                "timestamp": r["timestamp_label"],
                "date_filter": r["date_filter"],
                "llm_label": r["llm_label"],
                "rating": r["rating"],
            }
        )
    return result


def list_department_turns(department: str, limit: int = 200) -> list[dict[str, Any]]:
    dept = _clean_dept(department)
    init_db(dept)
    with _connect(dept) as conn:
        _ensure_schema(conn)
        rows = conn.execute(
            """
            SELECT t.id, t.session_id, t.department, t.query, t.answer, t.chunks_json,
                   t.elapsed, t.confidence, t.timestamp_label, t.date_filter, t.llm_label,
                   t.rating, s.title AS session_title
            FROM turns t
            LEFT JOIN sessions s ON t.session_id = s.session_id
            WHERE t.department = ?
            ORDER BY t.id ASC
            LIMIT ?
            """,
            (dept, limit),
        ).fetchall()
    out = []
    for r in rows:
        try:
            chunks = json.loads(r["chunks_json"] or "[]")
        except Exception:
            chunks = []
        out.append(
            {
                "id": r["id"],
                "session_id": r["session_id"],
                "session_title": r["session_title"] or "Chat",
                "department": r["department"],
                "query": r["query"],
                "answer": r["answer"],
                "chunks": chunks,
                "elapsed": r["elapsed"],
                "confidence": r["confidence"],
                "timestamp": r["timestamp_label"],
                "date_filter": r["date_filter"],
                "llm_label": r["llm_label"],
                "rating": r["rating"],
            }
        )
    return out


def set_turn_rating(turn_id: int, rating: int, department: str | None = None) -> None:
    depts = [_clean_dept(department)] if department else DEPARTMENTS
    for dept in depts:
        with _connect(dept) as conn:
            _ensure_schema(conn)
            cur = conn.execute("UPDATE turns SET rating = ? WHERE id = ?", (rating, turn_id))
            if cur.rowcount > 0:
                conn.commit()
                return


def append_turn(session_id: str, department: str, turn_data: dict[str, Any]) -> None:
    dept = _clean_dept(department)
    init_db(dept)
    now = time.time()
    query_text = (turn_data.get("query") or "").strip()
    with _connect(dept) as conn:
        _ensure_schema(conn)
        conn.execute(
            """
            INSERT INTO turns (
                session_id, department, query, answer, chunks_json, elapsed,
                confidence, timestamp_label, date_filter, llm_label, rating, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                session_id,
                dept,
                query_text,
                turn_data.get("answer", ""),
                json.dumps(turn_data.get("chunks") or [], ensure_ascii=False),
                float(turn_data.get("elapsed", 0.0)),
                int(turn_data.get("confidence", 0)),
                turn_data.get("timestamp", ""),
                turn_data.get("date_filter", "All Dates"),
                turn_data.get("llm_label", ""),
                int(turn_data.get("rating", 0)),
                now,
            ),
        )
        sess_row = conn.execute(
            "SELECT title FROM sessions WHERE session_id = ?",
            (session_id,),
        ).fetchone()
        new_title = sess_row["title"] if sess_row else "New Chat"
        if new_title == "New Chat" and query_text:
            new_title = query_text[:40] + ("..." if len(query_text) > 40 else "")
        conn.execute(
            "UPDATE sessions SET title = ?, updated_at = ? WHERE session_id = ?",
            (new_title, now, session_id),
        )
        conn.commit()


def delete_session(session_id: str) -> None:
    dept = _find_session_dept(session_id)
    with _connect(dept) as conn:
        _ensure_schema(conn)
        conn.execute("DELETE FROM turns WHERE session_id = ?", (session_id,))
        conn.execute("DELETE FROM sessions WHERE session_id = ?", (session_id,))
        conn.commit()

def remove_turns_for_meeting(department: str, meeting_id: str, title: str, meeting_date: str) -> int:
    dept = _clean_dept(department)
    init_db(dept)
    with _connect(dept) as conn:
        _ensure_schema(conn)
        rows = conn.execute(
            "SELECT id, chunks_json FROM turns WHERE department = ?",
            (dept,),
        ).fetchall()
        remove_ids = []
        for row in rows:
            try:
                chunks = json.loads(row["chunks_json"] or "[]")
            except Exception:
                chunks = []
            for chunk in chunks:
                if not isinstance(chunk, dict):
                    continue
                source_type = chunk.get("source_type", "")
                meeting_source = source_type in {"meeting_report", "meeting_transcript"}
                if chunk.get("meeting_id") == meeting_id or (
                    meeting_source
                    and chunk.get("title") == title
                    and str(chunk.get("date", "")) == str(meeting_date)
                ):
                    remove_ids.append(row["id"])
                    break
        if remove_ids:
            conn.executemany("DELETE FROM turns WHERE id = ?", [(item,) for item in remove_ids])
            conn.commit()
        return len(remove_ids)
