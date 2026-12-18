"""Robot drawing commands: the shared geometry + command wire types (mirroring
the vectorizer and the bot's TypeScript renderer), parsing, and canned test shapes.

Used by both the robot protocol and the sketch flow."""

from __future__ import annotations

import math
from typing import (
    Annotated,
    Any,
    Iterable,
    Literal,
    Mapping,
    Sequence,
    TypeAlias,
    Union,
)

from pydantic import BaseModel, Field, TypeAdapter

# --------------------------------------------------------------------------- #
# Shared geometry + drawing-command wire types
#
# The drawing commands mirror the discriminated union produced by the
# vectorizer (`arcline_vectorize`, typed in `svg.DrawingCommand`) and the
# bot's TypeScript renderer.
# --------------------------------------------------------------------------- #


class Point(BaseModel):
    """A position in the shared global frame (millimetres, x-right, y-down)."""

    x: float
    y: float


class Pose(BaseModel):
    """A position plus a heading (degrees, CCW positive, matching the vectorizer)."""

    x: float
    y: float
    headingDegrees: float = 0.0


class LineCommand(BaseModel):
    kind: Literal["line"] = "line"
    distance: float
    penDown: bool


class SpinCommand(BaseModel):
    kind: Literal["spin"] = "spin"
    degrees: float


class ArcCommand(BaseModel):
    kind: Literal["arc"] = "arc"
    radius: float
    degrees: float


DrawingCommand: TypeAlias = Annotated[
    Union[LineCommand, SpinCommand, ArcCommand], Field(discriminator="kind")
]


_DRAWING_COMMANDS_ADAPTER = TypeAdapter(list[DrawingCommand])


def parse_commands(raw: Iterable[Mapping[str, Any]]) -> list[DrawingCommand]:
    """Validate raw vectorizer command dicts into the typed discriminated-union
    models the coordinator consumes.

    The vectorizer (``release/vectorize.py``) emits commands as plain JSON-able
    dicts (its ``DrawingCommand`` *TypedDict*). The coordinator reaches into
    commands by attribute (``cmd.kind``, ``cmd.distance``, ...), so those dicts
    must be parsed into the Pydantic ``DrawingCommand`` models here before
    dispatch — don't rely on ``DrawingJob`` coercing them implicitly."""
    return _DRAWING_COMMANDS_ADAPTER.validate_python(list(raw))


# --------------------------------------------------------------------------- #
# Test shapes — canned drawings for exercising a robot end-to-end
#
# These let an admin confirm a newly-online bot can render a vectorization
# without pushing a real sketch through the combine/vectorize pipeline. They are
# ordinary DrawingCommands, so they flow through the exact same placement +
# dispatch path as a real drawing (see build_test_shape / enqueue_drawing).
# --------------------------------------------------------------------------- #

TestShape: TypeAlias = Literal["line", "square", "triangle", "sine_wave"]


def _polyline_to_commands(
    points: Sequence[tuple[float, float]],
) -> list[DrawingCommand]:
    """Turn a pen-down polyline (local mm, starting at the pen origin facing +x)
    into spin+line drawing commands.

    Each segment becomes a Spin to face it, then a pen-down Line of its length —
    the exact inverse of ``canvas.commands_to_strokes``'s turtle integration, so
    the bot redraws the polyline. Absolute size is irrelevant: the coordinator
    rescales the drawing to the target region's footprint at placement time."""
    commands: list[DrawingCommand] = []
    heading = 0.0
    for (x0, y0), (x1, y1) in zip(points, points[1:]):
        dx, dy = x1 - x0, y1 - y0
        length = math.hypot(dx, dy)
        if length < 1e-9:
            continue  # skip zero-length segments (e.g. a repeated point)
        target = math.degrees(math.atan2(dy, dx))
        turn = (target - heading + 180.0) % 360.0 - 180.0  # shortest turn to face it
        if abs(turn) > 1e-9:
            commands.append(SpinCommand(degrees=turn))
        commands.append(LineCommand(distance=length, penDown=True))
        heading = target
    return commands


def build_test_shape(shape: TestShape) -> list[DrawingCommand]:
    """Drawing commands for a simple calibration shape. Built at an arbitrary base
    size (~100mm); placement scales it to the target region's ``target_footprint``,
    so only the proportions here matter."""
    if shape == "line":
        return _polyline_to_commands([(0.0, 0.0), (100.0, 0.0)])
    if shape == "square":
        return _polyline_to_commands(
            [(0.0, 0.0), (100.0, 0.0), (100.0, 100.0), (0.0, 100.0), (0.0, 0.0)]
        )
    if shape == "triangle":
        height = 100.0 * math.sqrt(3.0) / 2.0  # equilateral, base 100 along +x
        return _polyline_to_commands(
            [(0.0, 0.0), (100.0, 0.0), (50.0, height), (0.0, 0.0)]
        )
    if shape == "sine_wave":
        # A row of alternating half-circles: not a true sine, but it evokes the
        # wavy shape at one arc per hump instead of ~a hundred line segments.
        radius, humps = 50.0, 4
        return [
            ArcCommand(radius=radius, degrees=180.0 if i % 2 == 0 else -180.0)
            for i in range(humps)
        ]
    raise ValueError(f"unknown test shape: {shape!r}")
