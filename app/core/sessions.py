from __future__ import annotations

import re
import threading
import time
import uuid
from collections import OrderedDict
from typing import Any, Optional

from fastapi import HTTPException

from app.core.config import settings
from app.models.schemas import PdfRecord, SessionRecord

UUID_RE = re.compile(
    r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$",
    re.IGNORECASE,
)

conversation_store: OrderedDict[str, SessionRecord] = OrderedDict()
stats: dict[str, int] = {"total_questions": 0, "correct_answers": 0}

store_lock = threading.RLock()
stats_lock = threading.Lock()


def validate_session_id(raw_id: Optional[str], *, create_if_missing: bool = True) -> str:
    if raw_id is None or not raw_id.strip():
        if create_if_missing:
            return str(uuid.uuid4())
        raise HTTPException(status_code=400, detail="session_id is required.")

    value = raw_id.strip().lower()
    if UUID_RE.fullmatch(value):
        return value
    raise HTTPException(status_code=400, detail="Invalid session_id format. Use a UUID.")


def new_session() -> SessionRecord:
    return {
        "history": [],
        "last_seen": time.monotonic(),
        "pdf": None,
        "mcq_store": [],
    }


def cleanup_sessions_locked() -> None:
    now = time.monotonic()
    expired = [
        sid for sid, data in conversation_store.items()
        if now - data.get("last_seen", now) > settings.SESSION_TTL_SECONDS
    ]
    for sid in expired:
        conversation_store.pop(sid, None)

    while len(conversation_store) > settings.MAX_SESSIONS:
        conversation_store.popitem(last=False)

    while sum(1 for data in conversation_store.values() if data.get("pdf")) > settings.MAX_PDF_SESSIONS:
        for sid, data in list(conversation_store.items()):
            if data.get("pdf"):
                conversation_store.pop(sid, None)
                break


def cleanup_sessions() -> None:
    with store_lock:
        cleanup_sessions_locked()


def get_or_create_session(session_id: str) -> SessionRecord:
    with store_lock:
        created = False
        if session_id not in conversation_store:
            conversation_store[session_id] = new_session()
            created = True
        session = conversation_store[session_id]
        session["last_seen"] = time.monotonic()
        conversation_store.move_to_end(session_id)
        if created or len(conversation_store) > settings.MAX_SESSIONS:
            cleanup_sessions_locked()
        return session


def get_existing_session(session_id: str) -> SessionRecord | None:
    with store_lock:
        session = conversation_store.get(session_id)
        if session is not None:
            session["last_seen"] = time.monotonic()
            conversation_store.move_to_end(session_id)
        return session


def upsert_pdf(session_id: str, pdf: PdfRecord) -> None:
    with store_lock:
        session = conversation_store.setdefault(session_id, new_session())
        session["pdf"] = pdf
        session["history"] = []
        session["mcq_store"] = []
        session["last_seen"] = time.monotonic()
        conversation_store.move_to_end(session_id)
        cleanup_sessions_locked()


def get_pdf_snapshot(session_id: str) -> PdfRecord | None:
    with store_lock:
        session = conversation_store.get(session_id)
        if not session:
            return None
        session["last_seen"] = time.monotonic()
        conversation_store.move_to_end(session_id)
        return session.get("pdf")


def get_history_snapshot(session_id: str) -> list[dict[str, str]]:
    with store_lock:
        session = conversation_store.get(session_id)
        if not session:
            return []
        return list(session.get("history", []))[-settings.MAX_HISTORY_TURNS * 2 :]


def append_history(session_id: str, user_content: str, assistant_content: str) -> int:
    with store_lock:
        session = conversation_store.get(session_id)
        if not session:
            return 0
        history = session.setdefault("history", [])
        history.append({"role": "user", "content": user_content[:4_000]})
        history.append({"role": "assistant", "content": assistant_content[:8_000]})
        session["history"] = history[-settings.MAX_HISTORY_TURNS * 2 :]
        session["last_seen"] = time.monotonic()
        conversation_store.move_to_end(session_id)
        return len(session["history"]) // 2


def store_quiz(session_id: str, questions: list[dict[str, Any]]) -> None:
    with store_lock:
        session = conversation_store.get(session_id)
        if session is None:
            raise HTTPException(status_code=404, detail="Session expired. Upload the PDF again.")
        session["mcq_store"] = questions
        session["last_seen"] = time.monotonic()
        conversation_store.move_to_end(session_id)


def get_quiz(session_id: str) -> list[dict[str, Any]]:
    with store_lock:
        session = conversation_store.get(session_id)
        return list(session.get("mcq_store", [])) if session else []


def clear_session(session_id: str) -> bool:
    with store_lock:
        return conversation_store.pop(session_id, None) is not None


def record_quiz_score(total: int, correct: int) -> None:
    with stats_lock:
        stats["total_questions"] += total
        stats["correct_answers"] += correct


def get_quiz_stats() -> dict[str, int]:
    with stats_lock:
        return dict(stats)


def memory_snapshot() -> dict[str, Any]:
    with store_lock:
        sessions = list(conversation_store.values())
    total_pages = sum(len(session["pdf"]["pages"]) for session in sessions if session.get("pdf"))
    total_chunks = sum(len(session["pdf"]["chunks"]) for session in sessions if session.get("pdf"))
    return {
        "active_sessions": len(sessions),
        "sessions_with_pdf": sum(1 for session in sessions if session.get("pdf")),
        "total_pages_in_memory": total_pages,
        "total_chunks_in_memory": total_chunks,
    }
