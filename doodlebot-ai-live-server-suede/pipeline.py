"""The combine + vectorize pipeline: turn a trio of sketch PNGs into robot
drawing commands.

DESIGN NOTE (shared gate): the semaphore bounding concurrent OpenAI combine
calls is module-level state, shared by every caller in the process. That matches
what it protects: OpenAI's rate limit applies to the whole API key, not to any
one caller. The flip side is that a test (or a second caller) shares the
server's slots and limit; if that starts to matter, move the gate onto an object
the caller creates.
"""

from __future__ import annotations

import asyncio
import base64
from datetime import datetime, timezone

from .combine import Combine
from .commands import DrawingCommand
from .config import (
    COMBINE_MAX_RETRIES,
    COMBINE_MODEL,
    COMBINE_PROMPT,
    MAX_CONCURRENT_COMBINES,
    PIPELINE_ATTEMPTS,
)
from .drawing import _vectorize_for_robot
from .retry import _combine_backoff, _is_retryable
from .storage import StoredResource, storage

# Process-wide gate bounding concurrent OpenAI combine calls. Built lazily in the
# running loop (see _combine_gate).
_gate_sem: asyncio.Semaphore | None = None
_gate_loop: asyncio.AbstractEventLoop | None = None


async def combine_and_vectorize(
    resources: list[StoredResource],
) -> list[DrawingCommand]:
    """Run the combine model over the trio and vectorize the result into the
    low-geometry drawing commands (for admin review + robot dispatch). Retries
    the whole (network + CPU) chain a couple of times before giving up.

    No SVG is stored here: the servable image is only rendered once the admin
    has approved (and possibly simplified) these commands — see
    Manager._finalize_vectorization."""
    last_exc: Exception | None = None
    for attempt in range(1, PIPELINE_ATTEMPTS + 1):
        try:
            # 1) Pull the trio's PNG bytes from S3, then combine them into a
            #    single PNG (reuses combine.py's bytes-based entrypoint).
            images = await asyncio.to_thread(
                lambda: [storage.read(r.key) for r in resources]
            )
            image_b64 = await _combine_call(images)
            combined_png = base64.b64decode(image_b64)

            ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
            await asyncio.to_thread(
                storage.put_combined_debug, combined_png, f"combined_{ts}.png"
            )

            # 2) Vectorize the combined drawing into the low-geometry robot
            #    strokes. These are what the admin reviews and what ultimately
            #    drives the robot.
            commands = await asyncio.to_thread(_vectorize_for_robot, combined_png)
            return commands
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            print(f"[sketches] combine/vectorize attempt {attempt} failed: {exc}")
    assert last_exc is not None
    raise last_exc


def _combine_gate() -> asyncio.Semaphore:
    """The process-wide semaphore bounding concurrent OpenAI combine calls.

    Created lazily inside the running loop (and rebuilt if the loop changes,
    e.g. between tests) so the semaphore is never awaited from a loop other
    than the one it was created on."""
    global _gate_sem, _gate_loop
    loop = asyncio.get_running_loop()
    if _gate_sem is None or _gate_loop is not loop:
        _gate_sem = asyncio.Semaphore(MAX_CONCURRENT_COMBINES)
        _gate_loop = loop
    return _gate_sem


async def _combine_call(images: list[bytes]) -> str:
    """Run one COMBINE_MODEL combine, gated for concurrency and retried with
    backoff on rate-limit / transient errors. Returns the combined PNG as
    base64.

    The gate is acquired *per attempt* and released while backing off, so a
    rate-limited call frees its slot for others instead of holding it idle
    through the wait."""
    attempt = 0
    while True:
        attempt += 1
        try:
            # Gate only the OpenAI call — the rate-limited resource — so no
            # more than MAX_CONCURRENT_COMBINES are ever in flight at once,
            # however many trios are combining. S3 reads + vectorization
            # aren't gated.
            async with _combine_gate():
                return await asyncio.to_thread(
                    Combine.openai_s3, COMBINE_MODEL, images, COMBINE_PROMPT
                )
        except Exception as exc:  # noqa: BLE001
            if attempt > COMBINE_MAX_RETRIES or not _is_retryable(exc):
                raise
            delay = _combine_backoff(attempt, exc)
            print(
                f"[sketches] combine call hit {type(exc).__name__} "
                f"(attempt {attempt}/{COMBINE_MAX_RETRIES}); "
                f"retrying in {delay:.1f}s"
            )
            await asyncio.sleep(delay)
