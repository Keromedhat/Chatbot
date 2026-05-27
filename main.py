from __future__ import annotations

import asyncio
import logging
import os
import time
import uuid
from contextlib import asynccontextmanager

import uvicorn
from fastapi import FastAPI
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from slowapi.errors import RateLimitExceeded
from slowapi import _rate_limit_exceeded_handler
from starlette.requests import Request

from app.ai.rag import get_embedder, get_reranker
from app.core.config import settings
from app.core.logging import logger, setup_logging
from app.core.rate_limit import limiter
from app.core.sessions import cleanup_sessions
from app.routes import core, pdf_tools, quiz, utility

setup_logging()


async def cleanup_loop(stop_event: asyncio.Event) -> None:
    while not stop_event.is_set():
        try:
            await asyncio.wait_for(stop_event.wait(), timeout=settings.CLEANUP_INTERVAL_SECONDS)
        except asyncio.TimeoutError:
            await run_in_threadpool(cleanup_sessions)


@asynccontextmanager
async def lifespan(app: FastAPI):
    stop_event = asyncio.Event()
    cleanup_task = asyncio.create_task(cleanup_loop(stop_event))
    if settings.PRELOAD_MODELS:
        await run_in_threadpool(get_embedder)
        if settings.ENABLE_RERANKER:
            await run_in_threadpool(get_reranker)
    yield
    stop_event.set()
    cleanup_task.cancel()


app = FastAPI(
    title=settings.APP_NAME,
    version="5.0.0",
    description="AI Study Assistant with PDF RAG, roadmap mode, quizzes, safer uploads, and Railway-ready defaults.",
    lifespan=lifespan,
)

app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.ALLOWED_ORIGINS,
    allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
    allow_headers=["*"],
    allow_credentials=False,
)


@app.middleware("http")
async def request_logging_middleware(request: Request, call_next):
    request_id = request.headers.get("x-request-id", str(uuid.uuid4()))
    started = time.perf_counter()
    status_code = 500
    try:
        response = await call_next(request)
        status_code = response.status_code
        response.headers["X-Request-ID"] = request_id
        return response
    finally:
        duration_ms = round((time.perf_counter() - started) * 1000, 2)
        session_id = request.headers.get("x-session-id")
        logging.getLogger("ai_study_assistant.access").info(
            "request_completed",
            extra={
                "request_id": request_id,
                "session_id": session_id,
                "method": request.method,
                "path": request.url.path,
                "status_code": status_code,
                "duration_ms": duration_ms,
            },
        )


app.include_router(core.router)
app.include_router(pdf_tools.router)
app.include_router(quiz.router)
app.include_router(utility.router)


if __name__ == "__main__":
    port = int(os.getenv("PORT", "8000"))
    reload = settings.APP_ENV == "development"
    uvicorn.run("main:app", host="0.0.0.0", port=port, reload=reload)
