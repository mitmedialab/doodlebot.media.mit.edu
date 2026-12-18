"""Vectorizing combined PNGs into robot commands, and rendering commands to SVG."""

from __future__ import annotations

import io
from typing import Sequence, cast

import numpy as np
from PIL import Image

from .commands import DrawingCommand, parse_commands
from .svg import DrawingCommand as VectorDrawingCommand
from .svg import commands_to_svg
from .vectorize import run_vectorization


def _commands_to_svg(commands: Sequence[VectorDrawingCommand]):
    return commands_to_svg(
        commands,
        show_pen_up=False,
        stroke_width=4.0,
        stroke="black",
        show_endpoints=False,
    )


def _vectorize_for_robot(png_bytes: bytes) -> list[DrawingCommand]:
    """Vectorize a combined PNG into the low-geometry (robot-drawn) commands.

    Runs the existing pipeline (release/vectorize.py). run_vectorization returns
    commands as plain JSON-able dicts; robot dispatch and the admin payload need
    the typed DrawingCommand models (attribute access), so parse them here."""
    pil = Image.open(io.BytesIO(png_bytes))
    pil.load()
    result = run_vectorization(np.asarray(pil))
    return parse_commands(result["low_geometry"])


def _render_commands_svg(commands: list[DrawingCommand]) -> str:
    """Render approved (possibly admin-simplified) drawing commands to a clean
    standalone SVG — pen-up travel moves hidden so the served image is just the
    black contour. The typed models are dumped back to the dict form
    commands_to_svg consumes."""
    return _commands_to_svg(
        [cast(VectorDrawingCommand, command.model_dump()) for command in commands]
    )
