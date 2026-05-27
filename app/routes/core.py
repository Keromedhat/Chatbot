from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, File, Form, Header, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from starlette.requests import Request

from app.ai.prompts import (
    build_chat_system_prompt,
    build_cs_roadmap_prompt,
    build_pdf_user_message,
    detect_cs_topic,
    detect_language,
    is_roadmap_intent,
)
from app.ai.providers import AIProviderError, AIProviderTimeout, ask_ai
from app.ai.rag import (
    build_pdf_record,
    find_relevant_chunks,
    persist_pdf_bytes,
    read_upload_limited,
    remove_persisted_pdf,
    restore_pdf_record,
    validate_pdf_upload,
)
from app.core.config import settings
from app.core.rate_limit import limiter
from app.core.sessions import (
    append_history,
    clear_session,
    get_existing_session,
    get_history_snapshot,
    get_or_create_session,
    get_pdf_snapshot,
    upsert_pdf,
    validate_session_id,
)
from app.models.schemas import ChatRequest, PdfRecord

router = APIRouter(tags=["Core"])


def ai_error_response(exc: AIProviderError) -> HTTPException:
    if isinstance(exc, AIProviderTimeout):
        return HTTPException(status_code=504, detail=str(exc))
    return HTTPException(status_code=502, detail=str(exc))


@router.get("/welcome", tags=["Utility"])
def welcome():
    return {
        "message": "Welcome. Upload a PDF, ask questions from it, generate summaries, or ask for a CS roadmap.",
        "modes": ["pdf", "roadmap", "auto"],
        "steps": {
            "pdf": "POST /upload_pdf without session_id, save returned session_id, then POST /chat with mode='pdf'.",
            "roadmap": "POST /chat with mode='roadmap'.",
            "auto": "POST /chat with mode='auto' and the assistant chooses PDF or roadmap behavior.",
        },
        "limits": {
            "pdf_mb": settings.MAX_PDF_MB,
            "pdf_pages": settings.MAX_PDF_PAGES,
            "session_ttl_seconds": settings.SESSION_TTL_SECONDS,
        },
    }


@router.post("/upload_pdf")
@limiter.limit("5/minute")
async def upload_pdf(
    request: Request,
    file: UploadFile = File(...),
    session_id: Optional[str] = Form(default=None),
    x_session_id: Optional[str] = Header(default=None),
):
    sid = validate_session_id(session_id or x_session_id)
    raw_bytes = await read_upload_limited(file)
    filename = validate_pdf_upload(file, raw_bytes)

    pdf_path = await run_in_threadpool(persist_pdf_bytes, sid, raw_bytes, filename)
    pdf_record = await run_in_threadpool(build_pdf_record, raw_bytes, filename, pdf_path)
    upsert_pdf(sid, pdf_record)

    return {
        "status": "PDF processed successfully",
        "session_id": sid,
        "filename": filename,
        "total_pages": len(pdf_record["pages"]),
        "total_chunks": len(pdf_record["chunks"]),
        "preview": pdf_record["chunks"][0][:220] + ("..." if len(pdf_record["chunks"][0]) > 220 else ""),
        "note": "Save this session_id in the frontend and send it with future chat requests.",
    }


async def ensure_pdf_record(session_id: str) -> PdfRecord | None:
    pdf_data = get_pdf_snapshot(session_id)
    if pdf_data:
        return pdf_data
    restored = await run_in_threadpool(restore_pdf_record, session_id)
    if restored:
        upsert_pdf(session_id, restored)
        return restored
    return None


@router.post("/chat")
@limiter.limit("15/minute")
async def chat(req: ChatRequest, request: Request):
    lang = detect_language(req.question)
    sid = validate_session_id(req.session_id)
    get_or_create_session(sid)
    history = get_history_snapshot(sid)
    mode = "roadmap" if req.mode == "cs_mentor" else req.mode

    if mode == "roadmap":
        return await answer_with_roadmap(sid, req, lang, history)

    if mode == "pdf":
        pdf_data = await ensure_pdf_record(sid)
        if not pdf_data:
            msg = "مفيش PDF مرفوع في الـ session دي." if lang == "ar" else "No PDF uploaded for this session."
            return {"answer": msg, "mode": "pdf", "session_id": sid}
        return await answer_from_pdf(sid, req, lang, history, pdf_data, strict_pdf=True)

    if is_roadmap_intent(req.question) and detect_cs_topic(req.question):
        return await answer_with_roadmap(sid, req, lang, history)

    pdf_data = await ensure_pdf_record(sid)
    if pdf_data:
        pdf_answer = await answer_from_pdf(sid, req, lang, history, pdf_data, strict_pdf=False)
        if pdf_answer is not None:
            return pdf_answer

    if detect_cs_topic(req.question):
        return await answer_with_roadmap(sid, req, lang, history)

    msg = (
        "مش لاقي السؤال في PDF، ومش واضح إنه طلب roadmap. اختار PDF أو Roadmap."
        if lang == "ar"
        else "I could not find this in the PDF, and it does not look like a roadmap request. Choose PDF or Roadmap."
    )
    return {"answer": msg, "mode": "none", "session_id": sid}


async def answer_from_pdf(
    sid: str,
    req: ChatRequest,
    lang: str,
    history: list[dict[str, str]],
    pdf_data: PdfRecord,
    *,
    strict_pdf: bool,
) -> dict | None:
    relevant = await run_in_threadpool(find_relevant_chunks, pdf_data, req.question)
    if not relevant:
        if strict_pdf:
            msg = (
                "السؤال ده مش واضح في الـ PDF المرفوع."
                if lang == "ar"
                else "This question is not clearly covered in the uploaded PDF."
            )
            return {"answer": msg, "mode": "pdf", "session_id": sid}
        return None

    system_prompt = build_chat_system_prompt(req.level, lang)
    user_msg = build_pdf_user_message("\n\n".join(relevant), req.question, lang)
    try:
        answer = await ask_ai(system_prompt, user_msg, max_tokens=1_200, history=history)
    except AIProviderError as exc:
        raise ai_error_response(exc) from exc

    history_len = append_history(sid, req.question, answer)
    return {"answer": answer, "mode": "pdf", "language": lang, "session_id": sid, "history_len": history_len}


async def answer_with_roadmap(
    sid: str,
    req: ChatRequest,
    lang: str,
    history: list[dict[str, str]],
) -> dict:
    cs_field = detect_cs_topic(req.question)
    if not cs_field:
        msg = (
            "مش قادر أحدد المجال من سؤالك. جرّب: عايز أتعلم Python."
            if lang == "ar"
            else "I could not detect the CS field. Try: I want to learn Python."
        )
        return {"answer": msg, "mode": "roadmap", "session_id": sid}

    system_prompt = build_cs_roadmap_prompt(cs_field, lang)
    user_msg = (
        f"سؤال الطالب: {req.question}\nمستواه: {req.level}\nالمجال: {cs_field}"
        if lang == "ar"
        else f"Student question: {req.question}\nLevel: {req.level}\nField: {cs_field}"
    )
    try:
        answer = await ask_ai(system_prompt, user_msg, max_tokens=1_500, history=history)
    except AIProviderError as exc:
        raise ai_error_response(exc) from exc

    history_len = append_history(sid, req.question, answer)
    return {
        "answer": answer,
        "mode": "roadmap",
        "field": cs_field,
        "language": lang,
        "session_id": sid,
        "history_len": history_len,
    }


@router.delete("/chat/history/{session_id}")
def clear_history(session_id: str):
    sid = validate_session_id(session_id, create_if_missing=False)
    removed = clear_session(sid)
    remove_persisted_pdf(sid)
    return {"status": "Session cleared" if removed else "Session not found", "session_id": sid}


@router.get("/chat/history/{session_id}")
def get_history(session_id: str):
    sid = validate_session_id(session_id, create_if_missing=False)
    session = get_existing_session(sid)
    if not session:
        return {"session_id": sid, "history_len": 0, "history": [], "pdf_info": None}
    history = session.get("history", [])
    pdf_info = None
    if session.get("pdf"):
        pdf_info = {
            "filename": session["pdf"]["filename"],
            "pages": len(session["pdf"]["pages"]),
            "chunks": len(session["pdf"]["chunks"]),
            "bytes": session["pdf"].get("bytes"),
        }
    return {"session_id": sid, "history_len": len(history) // 2, "history": history, "pdf_info": pdf_info}
