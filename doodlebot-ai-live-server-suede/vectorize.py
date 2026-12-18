"""Image -> robot drawing commands, via the Rust arc/line vectorizer."""

from .svg import DrawingCommand

# Rust port of the arc/line vectorizer (formerly the vendored
# arc_line_vectorization_suede package). Prebuilt wheels are pinned per
# platform in pyproject.toml; see
# https://github.com/pmalacho-mit/suede.doodlebot-vectorize
import arcline_vectorize

import numpy as np

from typing import TypedDict, cast


class VectorizationResult(TypedDict):
    """Return shape of :func:`run_vectorization`.

    ``low_geometry`` / ``high_geometry`` are the drawing commands as plain,
    JSON-able dicts (the vectorizer's ``DrawingCommand`` *TypedDict* form) —
    NOT the Pydantic ``DrawingCommand`` models in ``commands.py``. Callers
    that dispatch to a robot must parse them into those models first (see
    ``commands.parse_commands``).

    ``svg`` is a side-by-side low/high comparison; ``low_geometry_svg`` renders
    the low-geometry commands on their own — those are what we actually
    publish to a robot, so it's what the gallery shows after the eager
    vectorize completes."""

    low_geometry: list[DrawingCommand]
    high_geometry: list[DrawingCommand]
    svg: str
    low_geometry_svg: str


def run_vectorization(image_array: np.ndarray) -> VectorizationResult:
    """Vectorize ``np.asarray(pil_image)`` (grayscale, RGB or RGBA, 8-bit).

    The extension takes a row-major RGBA8 buffer. Alpha is only honoured for
    real RGBA input (composited over white); RGB/grayscale get an opaque alpha
    channel, matching how the original Python pipeline treated them. The
    extension releases the GIL, so ``asyncio.to_thread`` runs it in parallel.
    """
    arr = np.ascontiguousarray(image_array)
    if arr.dtype != np.uint8:
        raise ValueError(f"expected an 8-bit image, got dtype {arr.dtype}")
    h, w = arr.shape[:2]
    opaque = np.full((h, w), 255, np.uint8)
    if arr.ndim == 2:
        rgba, has_alpha = np.dstack([arr, arr, arr, opaque]), False
    elif arr.ndim == 3 and arr.shape[2] == 3:
        rgba, has_alpha = np.dstack([arr, opaque]), False
    elif arr.ndim == 3 and arr.shape[2] == 4:
        rgba, has_alpha = arr, True
    else:
        raise ValueError(f"unsupported image shape {arr.shape}")
    return cast(
        VectorizationResult,
        arcline_vectorize.vectorize(rgba.tobytes(), w, h, has_alpha),
    )
