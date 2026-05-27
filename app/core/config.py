from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()


def int_env(name: str, default: int, minimum: int, maximum: int) -> int:
    raw = os.getenv(name)
    if raw is None:
        return default
    try:
        value = int(raw)
    except ValueError:
        return default
    return max(minimum, min(maximum, value))


def float_env(name: str, default: float, minimum: float, maximum: float) -> float:
    raw = os.getenv(name)
    if raw is None:
        return default
    try:
        value = float(raw)
    except ValueError:
        return default
    return max(minimum, min(maximum, value))


def bool_env(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def csv_env(name: str) -> list[str]:
    return [part.strip() for part in os.getenv(name, "").split(",") if part.strip()]


def optional_path_env(name: str) -> str | None:
    raw = os.getenv(name, "").strip()
    return raw or None


@dataclass(frozen=True)
class Settings:
    APP_NAME: str = os.getenv("APP_NAME", "AI Study Assistant")
    APP_ENV: str = os.getenv("APP_ENV", "production").lower()
    LOG_LEVEL: str = os.getenv("LOG_LEVEL", "INFO").upper()
    ADMIN_API_KEY: str = os.getenv("ADMIN_API_KEY", "")

    GROQ_API_KEY: str = os.getenv("GROQ_API_KEY", "")
    OPENROUTER_API_KEY: str = os.getenv("OPENROUTER_API_KEY", "")
    GEMINI_API_KEY: str = os.getenv("GEMINI_API_KEY", "")

    GROQ_MODEL: str = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
    OPENROUTER_MODEL: str = os.getenv("OPENROUTER_MODEL", "auto")
    GEMINI_MODEL: str = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
    OPENROUTER_APP_URL: str = os.getenv("OPENROUTER_APP_URL", "")

    EMBEDDING_MODEL: str = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
    RERANKER_MODEL: str = os.getenv("RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")
    ENABLE_RERANKER: bool = bool_env("ENABLE_RERANKER", False)
    PRELOAD_MODELS: bool = bool_env("PRELOAD_MODELS", False)

    MAX_CONTENT_CHARS: int = int_env("MAX_CONTENT_CHARS", 25_000, 4_000, 200_000)
    MAX_PDF_MB: int = int_env("MAX_PDF_MB", 10, 1, 50)
    MAX_PDF_PAGES: int = int_env("MAX_PDF_PAGES", 100, 1, 1_000)
    MAX_EXTRACTED_CHARS: int = int_env("MAX_EXTRACTED_CHARS", 500_000, 20_000, 5_000_000)
    MAX_CHUNKS_PER_PDF: int = int_env("MAX_CHUNKS_PER_PDF", 500, 20, 5_000)
    CHUNK_WORDS: int = int_env("CHUNK_WORDS", 220, 80, 500)
    CHUNK_OVERLAP_WORDS: int = int_env("CHUNK_OVERLAP_WORDS", 45, 10, 160)

    FAISS_TOP_K: int = int_env("FAISS_TOP_K", 12, 3, 50)
    RERANK_TOP_K: int = int_env("RERANK_TOP_K", 5, 1, 12)
    MIN_VECTOR_SCORE: float = float_env("MIN_VECTOR_SCORE", 0.40, 0.0, 0.95)

    SESSION_TTL_SECONDS: int = int_env("SESSION_TTL_SECONDS", 7_200, 300, 86_400)
    MAX_SESSIONS: int = int_env("MAX_SESSIONS", 10, 1, 2_000)
    MAX_PDF_SESSIONS: int = int_env("MAX_PDF_SESSIONS", 1, 1, 500)
    MAX_HISTORY_TURNS: int = int_env("MAX_HISTORY_TURNS", 10, 1, 30)
    CLEANUP_INTERVAL_SECONDS: int = int_env("CLEANUP_INTERVAL_SECONDS", 60, 10, 3_600)

    PROVIDER_CONNECT_TIMEOUT: float = float_env("PROVIDER_CONNECT_TIMEOUT", 10.0, 1.0, 30.0)
    PROVIDER_READ_TIMEOUT: float = float_env("PROVIDER_READ_TIMEOUT", 45.0, 5.0, 120.0)
    AI_CALL_TIMEOUT: float = float_env("AI_CALL_TIMEOUT", 55.0, 10.0, 180.0)

    PDF_STORAGE_DIR: str | None = optional_path_env("PDF_STORAGE_DIR")
    HF_HOME: str | None = optional_path_env("HF_HOME")

    ALLOWED_ORIGINS: list[str] = None  # type: ignore[assignment]

    @property
    def MAX_PDF_BYTES(self) -> int:
        return self.MAX_PDF_MB * 1024 * 1024

    @property
    def PROVIDER_TIMEOUT(self) -> tuple[float, float]:
        return (self.PROVIDER_CONNECT_TIMEOUT, self.PROVIDER_READ_TIMEOUT)


def build_settings() -> Settings:
    settings = Settings()
    origins = csv_env("ALLOWED_ORIGINS")
    if not origins and settings.APP_ENV != "production":
        origins = ["*"]
    object.__setattr__(settings, "ALLOWED_ORIGINS", origins)

    if settings.HF_HOME:
        try:
            Path(settings.HF_HOME).mkdir(parents=True, exist_ok=True)
            os.environ.setdefault("HF_HOME", settings.HF_HOME)
        except OSError:
            pass

    if settings.PDF_STORAGE_DIR:
        try:
            Path(settings.PDF_STORAGE_DIR).mkdir(parents=True, exist_ok=True)
        except OSError:
            pass

    object.__setattr__(
        settings,
        "CHUNK_OVERLAP_WORDS",
        min(settings.CHUNK_OVERLAP_WORDS, settings.CHUNK_WORDS // 2),
    )
    return settings


settings = build_settings()
