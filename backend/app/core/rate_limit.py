import threading
import time
from collections import defaultdict, deque

from app.core.config import get_settings
from app.core.exceptions import RateLimitExceededError
from fastapi import Request


class SlidingWindowRateLimiter:
    """Thread-safe in-memory sliding window rate limiter keyed by scope + client IP."""

    def __init__(self) -> None:
        self._buckets: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def check(self, key: str, max_requests: int, window_seconds: int = 60) -> None:
        now = time.monotonic()
        cutoff = now - window_seconds
        with self._lock:
            bucket = self._buckets[key]
            while bucket and bucket[0] <= cutoff:
                bucket.popleft()
            if len(bucket) >= max_requests:
                retry_after = max(1, int(window_seconds - (now - bucket[0])) + 1)
                raise RateLimitExceededError(retry_after=retry_after)
            bucket.append(now)

    def reset(self) -> None:
        with self._lock:
            self._buckets.clear()


rate_limiter = SlidingWindowRateLimiter()


def _client_identifier(request: Request) -> str:
    forwarded = request.headers.get("x-forwarded-for")
    if forwarded:
        return forwarded.split(",")[0].strip()
    if request.client and request.client.host:
        return request.client.host
    return "unknown"


def rate_limit(scope: str):
    """Return a FastAPI dependency enforcing configured per-minute rate limits."""

    def _dependency(request: Request) -> None:
        settings = get_settings()
        if not settings.rate_limit_enabled:
            return
        limit = (
            settings.rate_limit_auth_per_minute
            if scope == "auth"
            else settings.rate_limit_api_per_minute
        )
        key = f"{scope}:{_client_identifier(request)}"
        rate_limiter.check(key=key, max_requests=limit, window_seconds=60)

    return _dependency
