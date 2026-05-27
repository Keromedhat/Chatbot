from __future__ import annotations

from typing import Any, Literal, Optional, TypedDict

from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2_000)
    level: Literal["beginner", "intermediate", "advanced"] = "intermediate"
    session_id: Optional[str] = Field(None, max_length=64)
    mode: Literal["auto", "pdf", "roadmap", "cs_mentor"] = "auto"


class SummarizeRequest(BaseModel):
    language: Literal["en", "ar"] = "en"
    page_range: Optional[str] = Field(None, max_length=32)
    session_id: Optional[str] = Field(None, max_length=64)


class QuestionRequest(BaseModel):
    language: Literal["en", "ar"] = "en"
    page_range: Optional[str] = Field(None, max_length=32)
    question_type: Literal["mcq", "essay", "true_false", "mixed"] = "mixed"
    num_questions: int = Field(5, ge=3, le=20)
    session_id: Optional[str] = Field(None, max_length=64)


class QuizRequest(BaseModel):
    difficulty: Literal["easy", "medium", "hard", "mixed"] = "mixed"
    num_questions: int = Field(5, ge=3, le=15)
    session_id: Optional[str] = Field(None, max_length=64)


class Answer(BaseModel):
    question_index: int = Field(..., ge=0, le=100)
    selected: Literal["A", "B", "C", "D", "a", "b", "c", "d"]


class SubmitRequest(BaseModel):
    answers: list[Answer]
    session_id: Optional[str] = Field(None, max_length=64)


class PdfRecord(TypedDict, total=False):
    chunks: list[str]
    pages: list[str]
    faiss_index: Any
    filename: str
    bytes: int
    uploaded_at: float
    embedding_model: str
    metric: str
    pdf_path: str | None


class SessionRecord(TypedDict):
    history: list[dict[str, str]]
    last_seen: float
    pdf: PdfRecord | None
    mcq_store: list[dict[str, Any]]
