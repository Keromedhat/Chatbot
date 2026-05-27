from __future__ import annotations

import logging

from fastapi import APIRouter, Body, HTTPException
from starlette.requests import Request

from app.ai.json_utils import normalize_mcq_items, parse_json_safe
from app.ai.providers import AIProviderError, AIProviderTimeout, ask_ai, safe_error
from app.ai.rag import trim_content
from app.core.rate_limit import limiter
from app.core.sessions import get_quiz, record_quiz_score, store_quiz, validate_session_id
from app.models.schemas import QuizRequest, SubmitRequest
from app.routes.deps import get_pdf_or_400

logger = logging.getLogger("ai_study_assistant.quiz")
router = APIRouter(tags=["Quiz"])


def ai_error_response(exc: AIProviderError) -> HTTPException:
    if isinstance(exc, AIProviderTimeout):
        return HTTPException(status_code=504, detail=str(exc))
    return HTTPException(status_code=502, detail=str(exc))


@router.post("/generate_mcq")
@limiter.limit("5/minute")
async def generate_mcq(request: Request, req: QuizRequest = Body(default_factory=QuizRequest)):
    sid, pdf_data = await get_pdf_or_400(req.session_id)
    num_q = max(3, min(15, req.num_questions))
    sample = trim_content("\n\n".join(pdf_data.get("chunks", [])))
    if not sample.strip():
        raise HTTPException(status_code=400, detail="No searchable text found in PDF.")

    diff_hint = {
        "easy": "basic recall and simple understanding",
        "medium": "conceptual understanding and application",
        "hard": "analysis, comparison, and problem solving",
        "mixed": "a balanced mix of easy, medium, and hard questions",
    }[req.difficulty]

    system_prompt = f"""
You are a CS professor creating a real exam quiz.
Generate exactly {num_q} MCQ questions based on the provided text.
Difficulty: {req.difficulty} - {diff_hint}

Return only a valid JSON array:
[
  {{
    "question": "...",
    "topic": "...",
    "difficulty": "easy|medium|hard",
    "options": {{"A": "...", "B": "...", "C": "...", "D": "..."}},
    "answer": "A",
    "explanation": "...",
    "hint": "..."
  }}
]

Rules:
- JSON array only.
- Exactly 4 options: A, B, C, D.
- Only one correct answer.
- Use only the supplied text.
- Questions must test understanding, not copied wording.
""".strip()

    try:
        raw = await ask_ai(system_prompt, sample, max_tokens=4_000)
        questions = normalize_mcq_items(parse_json_safe(raw), num_q)
    except AIProviderError as exc:
        raise ai_error_response(exc) from exc
    except Exception as exc:
        logger.warning("Invalid MCQ generation response: %s", safe_error(exc))
        raise HTTPException(status_code=502, detail="AI returned invalid quiz JSON. Please try again.") from exc

    store_quiz(sid, questions)
    return {"session_id": sid, "difficulty": req.difficulty, "total_questions": len(questions), "questions": questions}


@router.post("/submit_answers")
@limiter.limit("20/minute")
async def submit_answers(request: Request, req: SubmitRequest):
    if not req.answers or len(req.answers) > 50:
        raise HTTPException(status_code=400, detail="Submit between 1 and 50 answers.")

    sid = validate_session_id(req.session_id, create_if_missing=False)
    mcq_store = get_quiz(sid)
    if not mcq_store:
        raise HTTPException(status_code=400, detail="Generate a quiz first via /generate_mcq.")

    correct_count = 0
    results: list[dict] = []

    for item in req.answers:
        idx = item.question_index
        if idx >= len(mcq_store):
            continue
        question = mcq_store[idx]
        selected = item.selected.upper()
        correct_answer = str(question["answer"]).upper()
        is_correct = selected == correct_answer
        correct_count += int(is_correct)
        results.append({
            "question": question["question"],
            "topic": question.get("topic", "N/A"),
            "your_answer": selected,
            "correct_answer": correct_answer,
            "is_correct": is_correct,
            "explanation": question.get("explanation", ""),
            "hint": question.get("hint", ""),
            "difficulty": question.get("difficulty", "N/A"),
        })

    if not results:
        raise HTTPException(status_code=400, detail="No submitted question_index matched the active quiz.")

    total = len(results)
    accuracy = round((correct_count / total) * 100, 1)
    record_quiz_score(total, correct_count)

    if accuracy >= 90:
        feedback = "Excellent. You mastered this material."
    elif accuracy >= 70:
        feedback = "Good job. Review the questions you missed."
    elif accuracy >= 50:
        feedback = "Fair. Focus on the concepts you got wrong."
    else:
        feedback = "Keep studying. Re-read the material and try again."

    return {
        "session_id": sid,
        "score": f"{correct_count}/{total}",
        "accuracy": f"{accuracy}%",
        "feedback": feedback,
        "results": results,
    }
