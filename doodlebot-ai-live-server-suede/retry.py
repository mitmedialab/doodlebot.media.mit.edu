"""Retry/backoff policy for the OpenAI combine call."""

from __future__ import annotations

import random

import openai

from .config import COMBINE_BACKOFF_BASE, COMBINE_BACKOFF_MAX


def _is_retryable(exc: Exception) -> bool:
    """Whether a failed combine call is worth retrying: OpenAI rate limits (429)
    and transient server/connection errors, not client errors (bad request, auth)
    which would just fail again."""
    if isinstance(
        exc,
        (
            openai.RateLimitError,
            openai.APITimeoutError,
            openai.APIConnectionError,
            openai.InternalServerError,
        ),
    ):
        return True
    # Fall back to the status code for anything that isn't one of those exact
    # types (e.g. a wrapped/re-raised error, or a test double).
    status = getattr(exc, "status_code", None)
    if status is None:
        status = getattr(exc, "status", None)
    return status == 429 or (isinstance(status, int) and 500 <= status < 600)


def _retry_after_seconds(exc: Exception) -> float | None:
    """The server-requested wait from a Retry-After header, if the error carries
    one — respected over our own backoff so we don't hammer ahead of the reset."""
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None)
    if not headers:
        return None
    value = headers.get("retry-after")
    if value is None:
        return None
    try:
        return max(0.0, float(value))
    except (TypeError, ValueError):
        return None


def _combine_backoff(attempt: int, exc: Exception) -> float:
    """Seconds to wait before combine retry ``attempt`` (1-based). Prefers the
    server's Retry-After; otherwise exponential backoff with full jitter, capped
    at COMBINE_BACKOFF_MAX."""
    retry_after = _retry_after_seconds(exc)
    if retry_after is not None:
        return retry_after
    ceiling = min(COMBINE_BACKOFF_MAX, COMBINE_BACKOFF_BASE * (2 ** (attempt - 1)))
    return random.uniform(0.0, ceiling)
