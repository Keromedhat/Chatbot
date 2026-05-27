from __future__ import annotations

from fastapi import HTTPException
from fastapi.concurrency import run_in_threadpool

from app.ai.rag import restore_pdf_record
from app.core.sessions import get_pdf_snapshot, upsert_pdf, validate_session_id
from app.models.schemas import PdfRecord


async def get_pdf_or_400(session_id: str | None) -> tuple[str, PdfRecord]:
    sid = validate_session_id(session_id, create_if_missing=False)
    pdf_data = get_pdf_snapshot(sid)
    if pdf_data:
        return sid, pdf_data

    restored = await run_in_threadpool(restore_pdf_record, sid)
    if restored:
        upsert_pdf(sid, restored)
        return sid, restored

    raise HTTPException(status_code=400, detail="No PDF found for this session. Upload via /upload_pdf first.")
