from __future__ import annotations

from fastapi import APIRouter, Body, HTTPException
from starlette.requests import Request

from app.ai.json_utils import parse_json_safe
from app.ai.providers import AIProviderError, AIProviderTimeout, ask_ai
from app.ai.rag import get_pages_text, trim_content
from app.core.rate_limit import limiter
from app.models.schemas import QuestionRequest, SummarizeRequest
from app.routes.deps import get_pdf_or_400

router = APIRouter(tags=["PDF Tools"])


def ai_error_response(exc: AIProviderError) -> HTTPException:
    if isinstance(exc, AIProviderTimeout):
        return HTTPException(status_code=504, detail=str(exc))
    return HTTPException(status_code=502, detail=str(exc))


@router.post("/summarize")
@limiter.limit("10/minute")
async def summarize(request: Request, req: SummarizeRequest = Body(default_factory=SummarizeRequest)):
    sid, pdf_data = await get_pdf_or_400(req.session_id)
    content = trim_content(get_pages_text(pdf_data, req.page_range))
    if not content.strip():
        raise HTTPException(status_code=400, detail="No text found in the specified page range.")

    total_pages = len(pdf_data["pages"])
    page_info = req.page_range or f"1-{total_pages}"

    if req.language == "ar":
        system_prompt = f"""
أنت مدرس CS بتشرح بالعربي المصري البسيط.
لخص الصفحات {page_info} من الـ PDF وارجع JSON فقط:
{{
  "main_topics": [{{"title": "...", "summary": "..."}}],
  "key_concepts": [{{"concept": "...", "explanation": "..."}}],
  "important_details": ["...","...","...","...","..."],
  "exam_questions": ["...","...","...","...","..."]
}}
القواعد:
- JSON فقط بدون Markdown.
- بالظبط 5 عناصر في كل array.
- استخدم النص المرفق فقط.
""".strip()
    else:
        system_prompt = f"""
You are a CS study assistant. Summarize pages {page_info} of the PDF.
Return only valid JSON:
{{
  "main_topics": [{{"title": "...", "summary": "..."}}],
  "key_concepts": [{{"concept": "...", "explanation": "..."}}],
  "important_details": ["...","...","...","...","..."],
  "exam_questions": ["...","...","...","...","..."]
}}
Rules:
- JSON only, no markdown.
- Exactly 5 items in every array.
- Use only the supplied text.
""".strip()

    try:
        raw = await ask_ai(system_prompt, content, max_tokens=2_500)
    except AIProviderError as exc:
        raise ai_error_response(exc) from exc

    return {"language": req.language, "session_id": sid, "page_range": page_info, "sections": parse_json_safe(raw)}


@router.post("/generate_questions")
@limiter.limit("10/minute")
async def generate_questions(request: Request, req: QuestionRequest = Body(default_factory=QuestionRequest)):
    sid, pdf_data = await get_pdf_or_400(req.session_id)
    content = trim_content(get_pages_text(pdf_data, req.page_range))
    if not content.strip():
        raise HTTPException(status_code=400, detail="No text found in the specified page range.")

    total_pages = len(pdf_data["pages"])
    page_info = req.page_range or f"1-{total_pages}"
    n = max(3, min(20, req.num_questions))
    q_desc = {
        "mcq": "multiple-choice",
        "essay": "essay",
        "true_false": "true/false",
        "mixed": "mixed MCQ, true/false, and short-answer",
    }[req.question_type]

    if req.language == "ar":
        system_prompt = f"""
أنت أستاذ CS بيعمل امتحان حقيقي.
اعمل بالظبط {n} سؤال ({q_desc}) من الصفحات {page_info}.
ارجع JSON array فقط. كل عنصر:
{{
  "number": 1,
  "type": "mcq|essay|true_false",
  "difficulty": "easy|medium|hard",
  "question": "...",
  "options": {{"A": "...", "B": "...", "C": "...", "D": "..."}} أو null,
  "answer": "...",
  "explanation": "...",
  "hint": "..."
}}
القواعد:
- JSON فقط.
- الأسئلة تقيس الفهم.
- استخدم النص المرفق فقط.
""".strip()
    else:
        system_prompt = f"""
You are a CS professor creating a real exam.
Generate exactly {n} {q_desc} questions from pages {page_info}.
Return only a JSON array. Each item:
{{
  "number": 1,
  "type": "mcq|essay|true_false",
  "difficulty": "easy|medium|hard",
  "question": "...",
  "options": {{"A": "...", "B": "...", "C": "...", "D": "..."}} or null,
  "answer": "...",
  "explanation": "...",
  "hint": "..."
}}
Rules:
- JSON only.
- Test understanding.
- Use only the supplied text.
""".strip()

    try:
        raw = await ask_ai(system_prompt, content, max_tokens=2_500)
    except AIProviderError as exc:
        raise ai_error_response(exc) from exc

    return {
        "language": req.language,
        "session_id": sid,
        "page_range": page_info,
        "question_type": req.question_type,
        "num_questions": n,
        "questions": parse_json_safe(raw),
    }


@router.post("/extract_keypoints")
@limiter.limit("10/minute")
async def extract_keypoints(request: Request, req: SummarizeRequest = Body(default_factory=SummarizeRequest)):
    sid, pdf_data = await get_pdf_or_400(req.session_id)
    content = trim_content(get_pages_text(pdf_data, req.page_range))
    if not content.strip():
        raise HTTPException(status_code=400, detail="No text found in the specified page range.")

    system_prompt = """
You are a CS tutor extracting study points.
Return only valid JSON:
{
  "key_concepts": ["...","...","...","...","..."],
  "definitions": [{"term": "...", "definition": "..."}],
  "important_notes": ["...","...","...","...","..."]
}
Rules:
- Use only the supplied text.
- Exactly 5 key concepts and 5 important notes.
- Include 5 definitions.
- Do not copy long sentences directly.
""".strip()

    try:
        raw = await ask_ai(system_prompt, content, max_tokens=2_000)
    except AIProviderError as exc:
        raise ai_error_response(exc) from exc

    return {"session_id": sid, "keypoints": parse_json_safe(raw)}
