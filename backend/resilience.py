"""Retry helpers with exponential backoff and transient-error classification."""

from __future__ import annotations

import asyncio
import random
import re
from typing import Awaitable, Callable, TypeVar

import httpx

from config import MAX_RETRIES, RETRY_BASE_DELAY, RETRY_MAX_DELAY

T = TypeVar("T")

_TRANSIENT_STATUS = {429, 500, 502, 503, 504}
_TRANSIENT_PATTERNS = re.compile(
    r"(timeout|timed out|rate.?limit|overloaded|temporarily|connection reset|"
    r"connection refused|service unavailable|too many requests|503|429|502|504)",
    re.IGNORECASE,
)


class TransientError(Exception):
    """Raised to signal a retryable failure."""

    def __init__(self, message: str, cause: Exception | None = None):
        super().__init__(message)
        self.cause = cause


def is_transient(exc: BaseException) -> bool:
    """Return True if the exception represents a transient / retryable error."""
    if isinstance(exc, TransientError):
        return True
    if isinstance(exc, asyncio.TimeoutError):
        return True
    if isinstance(exc, (ConnectionError, ConnectionResetError, TimeoutError, OSError)):
        msg = str(exc).lower()
        if any(k in msg for k in ("reset", "refused", "broken pipe", "timed out")):
            return True
    if isinstance(exc, httpx.HTTPStatusError):
        return exc.response.status_code in _TRANSIENT_STATUS
    if isinstance(exc, httpx.RequestError):
        return True

    msg = str(exc).lower()
    if _TRANSIENT_PATTERNS.search(msg):
        return True

    # google-genai / fal may wrap HTTP errors in generic exceptions
    status_match = re.search(r"\b(429|50[0234])\b", msg)
    if status_match:
        return True

    return False


async def with_retries(
    fn: Callable[[], Awaitable[T]],
    *,
    attempts: int = MAX_RETRIES,
    base_delay: float = RETRY_BASE_DELAY,
    max_delay: float = RETRY_MAX_DELAY,
    label: str = "operation",
) -> T:
    """Run an async callable with exponential backoff + jitter on transient errors."""
    last_exc: BaseException | None = None
    for attempt in range(1, attempts + 1):
        try:
            return await fn()
        except Exception as exc:
            if not is_transient(exc):
                raise
            last_exc = exc
            if attempt >= attempts:
                break
            delay = min(base_delay * (2 ** (attempt - 1)), max_delay)
            jitter = random.uniform(0, delay * 0.25)
            await asyncio.sleep(delay + jitter)
    raise TransientError(
        f"{label} failed after {attempts} attempts: {last_exc}",
        cause=last_exc if isinstance(last_exc, Exception) else None,
    )
