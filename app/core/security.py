from __future__ import annotations

from fastapi import Header, HTTPException
from slowapi.util import get_remote_address
from starlette.requests import Request

from app.core.config import settings


def rate_limit_key(request: Request) -> str:
    return get_remote_address(request) or "unknown"


def require_admin(x_admin_key: str | None = Header(default=None)) -> None:
    if settings.ADMIN_API_KEY:
        if x_admin_key != settings.ADMIN_API_KEY:
            raise HTTPException(status_code=401, detail="Invalid admin key.")
        return
    if settings.APP_ENV == "production":
        raise HTTPException(status_code=404, detail="Not found.")
