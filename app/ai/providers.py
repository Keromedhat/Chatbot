from __future__ import annotations

import asyncio
import logging
import threading
from typing import Any

import requests
from fastapi.concurrency import run_in_threadpool
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from app.core.config import settings

try:
    from groq import Groq

    GROQ_SDK_AVAILABLE = True
except ImportError:
    Groq = None
    GROQ_SDK_AVAILABLE = False

try:
    from google import genai
    from google.genai import types

    GEMINI_AVAILABLE = True
except ImportError:
    genai = None
    types = None
    GEMINI_AVAILABLE = False

logger = logging.getLogger("ai_study_assistant.providers")

provider_lock = threading.Lock()
_groq_client: Any = None
_gemini_client: Any = None


class AIProviderError(RuntimeError):
    pass


class AIProviderTimeout(AIProviderError):
    pass


def http_session() -> requests.Session:
    session = requests.Session()
    retry = Retry(
        total=2,
        connect=2,
        read=2,
        backoff_factor=0.6,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=frozenset(["POST"]),
        raise_on_status=False,
    )
    adapter = HTTPAdapter(max_retries=retry, pool_connections=20, pool_maxsize=20)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    return session


_http = http_session()


def safe_error(exc: Exception) -> str:
    message = str(exc)
    for secret in [settings.GROQ_API_KEY, settings.OPENROUTER_API_KEY, settings.GEMINI_API_KEY]:
        if secret:
            message = message.replace(secret, "***")
    return message[:300]


def get_groq_client() -> Any:
    global _groq_client
    if not (GROQ_SDK_AVAILABLE and settings.GROQ_API_KEY):
        return None
    if _groq_client is None:
        with provider_lock:
            if _groq_client is None:
                _groq_client = Groq(api_key=settings.GROQ_API_KEY)
    return _groq_client


def get_gemini_client() -> Any:
    global _gemini_client
    if not (GEMINI_AVAILABLE and settings.GEMINI_API_KEY):
        return None
    if _gemini_client is None:
        with provider_lock:
            if _gemini_client is None:
                _gemini_client = genai.Client(api_key=settings.GEMINI_API_KEY)
    return _gemini_client


def build_messages(
    system_prompt: str,
    user_content: str,
    history: list[dict[str, str]] | None = None,
) -> list[dict[str, str]]:
    messages = [{"role": "system", "content": system_prompt}]
    for msg in (history or [])[-settings.MAX_HISTORY_TURNS * 2 :]:
        role = msg.get("role")
        content = str(msg.get("content", ""))[:4_000]
        if role in {"user", "assistant"} and content:
            messages.append({"role": role, "content": content})
    messages.append({"role": "user", "content": user_content})
    return messages


def messages_to_gemini_text(messages: list[dict[str, str]]) -> tuple[str, str]:
    system_prompt = messages[0]["content"]
    lines = []
    for msg in messages[1:]:
        role = "student" if msg["role"] == "user" else "assistant"
        lines.append(f"{role}: {msg['content']}")
    return system_prompt, "\n\n".join(lines)


def extract_chat_content(payload: dict[str, Any]) -> str:
    choices = payload.get("choices") or []
    if not choices:
        raise AIProviderError("Provider returned no choices.")
    message = choices[0].get("message") or {}
    content = message.get("content")
    if isinstance(content, list):
        content = "".join(part.get("text", "") for part in content if isinstance(part, dict))
    if not isinstance(content, str) or not content.strip():
        raise AIProviderError("Provider returned an empty response.")
    return content.strip()


def call_groq(messages: list[dict[str, str]], max_tokens: int) -> str:
    client = get_groq_client()
    if client is None:
        raise AIProviderError("Groq is not configured.")
    response = client.chat.completions.create(
        model=settings.GROQ_MODEL,
        messages=messages,
        max_tokens=max_tokens,
        temperature=0.35,
        timeout=settings.PROVIDER_READ_TIMEOUT,
    )
    content = response.choices[0].message.content
    if not content:
        raise AIProviderError("Groq returned an empty response.")
    return content.strip()


def call_openrouter(messages: list[dict[str, str]], max_tokens: int) -> str:
    if not settings.OPENROUTER_API_KEY:
        raise AIProviderError("OpenRouter is not configured.")

    headers = {
        "Authorization": f"Bearer {settings.OPENROUTER_API_KEY}",
        "Content-Type": "application/json",
        "X-Title": settings.APP_NAME,
    }
    if settings.OPENROUTER_APP_URL:
        headers["HTTP-Referer"] = settings.OPENROUTER_APP_URL

    response = _http.post(
        "https://openrouter.ai/api/v1/chat/completions",
        headers=headers,
        json={
            "model": settings.OPENROUTER_MODEL,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": 0.35,
        },
        timeout=settings.PROVIDER_TIMEOUT,
    )
    response.raise_for_status()
    return extract_chat_content(response.json())


def call_gemini(messages: list[dict[str, str]], max_tokens: int) -> str:
    client = get_gemini_client()
    if client is None:
        raise AIProviderError("Gemini is not configured.")
    system_prompt, content = messages_to_gemini_text(messages)
    response = client.models.generate_content(
        model=settings.GEMINI_MODEL,
        contents=content,
        config=types.GenerateContentConfig(
            system_instruction=system_prompt,
            temperature=0.35,
            max_output_tokens=max_tokens,
        ),
    )
    text = getattr(response, "text", None)
    if not text:
        raise AIProviderError("Gemini returned an empty response.")
    return text.strip()


def ask_ai_sync(
    system_prompt: str,
    user_content: str,
    max_tokens: int = 1_200,
    history: list[dict[str, str]] | None = None,
) -> str:
    messages = build_messages(system_prompt, user_content, history)
    provider_available = False

    if GROQ_SDK_AVAILABLE and settings.GROQ_API_KEY:
        provider_available = True
        try:
            return call_groq(messages, max_tokens)
        except Exception as exc:
            logger.warning("Groq failed: %s", safe_error(exc))

    if settings.OPENROUTER_API_KEY:
        provider_available = True
        try:
            return call_openrouter(messages, max_tokens)
        except Exception as exc:
            logger.warning("OpenRouter failed: %s", safe_error(exc))

    if GEMINI_AVAILABLE and settings.GEMINI_API_KEY:
        provider_available = True
        try:
            return call_gemini(messages, max_tokens)
        except Exception as exc:
            logger.warning("Gemini failed: %s", safe_error(exc))

    if not provider_available:
        raise AIProviderError("No AI provider is configured. Set GROQ_API_KEY, OPENROUTER_API_KEY, or GEMINI_API_KEY.")
    raise AIProviderError("All AI providers failed. Try again later.")


async def ask_ai(
    system_prompt: str,
    user_content: str,
    max_tokens: int = 1_200,
    history: list[dict[str, str]] | None = None,
) -> str:
    try:
        return await asyncio.wait_for(
            run_in_threadpool(ask_ai_sync, system_prompt, user_content, max_tokens, history),
            timeout=settings.AI_CALL_TIMEOUT,
        )
    except asyncio.TimeoutError as exc:
        raise AIProviderTimeout("AI request timed out. Please try again.") from exc
