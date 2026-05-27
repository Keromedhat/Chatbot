from slowapi import Limiter

from app.core.security import rate_limit_key

limiter = Limiter(key_func=rate_limit_key)
