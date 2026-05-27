from __future__ import annotations

from fastapi import APIRouter, Depends

from app.ai import rag
from app.core.config import settings
from app.core.security import require_admin
from app.core.sessions import get_quiz_stats, memory_snapshot

router = APIRouter(tags=["Utility"])


@router.get("/health")
def health_check():
    return {"status": "ok", "version": "5.0.0", "environment": settings.APP_ENV}


@router.get("/health/details", dependencies=[Depends(require_admin)])
def health_details():
    snapshot = memory_snapshot()
    snapshot.update({
        "version": "5.0.0",
        "models": {
            "embedding_model": settings.EMBEDDING_MODEL,
            "embedding_loaded": rag._embedder is not None,
            "reranker_model": settings.RERANKER_MODEL if settings.ENABLE_RERANKER else None,
            "reranker_loaded": rag._reranker is not None,
            "reranker_enabled": settings.ENABLE_RERANKER,
        },
        "rag_settings": {
            "faiss_metric": "cosine_similarity",
            "faiss_retrieval": f"top {settings.FAISS_TOP_K}",
            "min_vector_score": settings.MIN_VECTOR_SCORE,
            "after_reranking": f"top {settings.RERANK_TOP_K}",
            "chunk_words": settings.CHUNK_WORDS,
            "chunk_overlap_words": settings.CHUNK_OVERLAP_WORDS,
        },
        "limits": {
            "pdf_size": f"{settings.MAX_PDF_MB}MB",
            "pdf_pages": settings.MAX_PDF_PAGES,
            "max_sessions": settings.MAX_SESSIONS,
            "max_pdf_sessions": settings.MAX_PDF_SESSIONS,
            "session_ttl_seconds": settings.SESSION_TTL_SECONDS,
        },
        "ai_providers": {
            "groq": bool(settings.GROQ_API_KEY),
            "openrouter": bool(settings.OPENROUTER_API_KEY),
            "gemini": bool(settings.GEMINI_API_KEY),
        },
    })
    return snapshot


@router.get("/stats", dependencies=[Depends(require_admin)])
def get_stats():
    quiz_stats = get_quiz_stats()
    total = quiz_stats["total_questions"]
    correct = quiz_stats["correct_answers"]
    accuracy = round((correct / total) * 100, 1) if total else 0
    return {
        "quiz_stats": {
            "total_questions_answered": total,
            "correct_answers": correct,
            "accuracy": f"{accuracy}%",
        },
        **memory_snapshot(),
    }
