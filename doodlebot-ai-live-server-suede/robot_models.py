"""Robot protocol wire types: canvas configuration, the check-in request/response,
drawing jobs, and the admin endpoints' response models."""

from __future__ import annotations

from typing import (
    Annotated,
    Literal,
    Optional,
    TypeAlias,
    Union,
)

from pydantic import BaseModel, Field

from .canvas import (
    PlacedDrawing,
)
from .commands import DrawingCommand, Point, Pose


class ArucoMarker(BaseModel):
    """A fiducial marker at a known global position the bot localizes against."""

    id: int
    position: Point
    sizeMm: Optional[float] = None
    yawRadians: Optional[float] = (
        None  # server-derived from the canvas edge; ignored on input
    )


# --------------------------------------------------------------------------- #
# Canvas configuration (static config + admin endpoint)
# --------------------------------------------------------------------------- #


class RegionConfig(BaseModel):
    id: str
    x: float
    y: float
    width: float
    height: float
    robot: Optional[str] = None  # the robot name assigned to draw this region
    color: Optional[str] = "#000"


class PlacementSettings(BaseModel):
    cellMm: float = 5.0
    penMm: float = 5.0
    clearanceMm: float = 8.0
    searchStepCells: int = 2
    angleStepDeg: float = 15.0  # rotations tried = 0, step, 2·step, … < 360
    strategy: Literal["origin", "scatter"] = "scatter"
    targetFootprintMm: float = 200.0  # scale each drawing so its longest side is ~this
    minFootprintScale: float = 0.4  # shrink floor, as a fraction of targetFootprintMm


class CanvasConfig(BaseModel):
    id: str
    width: float
    height: float
    general_buffer: float = 30.0  # mm of clearance between separate drawings
    markers: list[ArucoMarker] = []
    regions: list[RegionConfig] = []
    placement: PlacementSettings = PlacementSettings()
    drawings: list[PlacedDrawing] = []


# --------------------------------------------------------------------------- #
# Poll (check-in) request / response
# --------------------------------------------------------------------------- #


RobotStatus: TypeAlias = Literal["locating", "ready", "drawing"]


class CheckIn:
    """The ~1s poll: bot → server report, and the server → bot reply."""

    class Request(BaseModel):
        name: str
        status: RobotStatus
        pose: Pose

    class Wait(BaseModel):
        """Nothing to draw yet — keep polling."""

        action: Literal["wait"] = "wait"
        pollAfterSeconds: float = 1.0

    class Draw(BaseModel):
        """A drawing assignment: navigate to ``navigateTo`` then run ``commands``.

        ``navigateTo`` is the drawing's first ink point in the global frame, and
        ``navigateTo.headingDegrees`` is the approach heading — the drawing's own
        start heading plus the rotation the placement search chose for a tight
        fit. ``commands`` is the drawing with its (pen-up) lead-in stripped off,
        since the bot drives straight to the first ink point instead.
        """

        action: Literal["draw"] = "draw"
        jobId: str
        navigateTo: Pose
        navigateFrom: Pose
        commands: list[DrawingCommand]
        exitPose: Optional[Pose] = None


CheckInResponse: TypeAlias = Annotated[
    Union[CheckIn.Draw, CheckIn.Wait], Field(discriminator="action")
]


class DrawingJob(BaseModel):
    """A unit of work: a vectorized drawing awaiting a bot + a place to put it."""

    jobId: str
    commands: list[DrawingCommand]
    exitPose: Optional[Pose] = None
    sourceFilename: Optional[str] = None
    robotName: Optional[str] = None
    """If set, only this bot may draw the job — the placement search considers it
    alone and the job never reroutes to a different bot (used by the admin test-draw
    flow to target one robot). None ⇒ the normal next-best-ready-bot selection."""


class RobotPool(BaseModel):
    """Admin/debug view of the coordinator state."""

    class Bot(BaseModel):
        name: str
        status: RobotStatus
        pose: Pose
        region: Optional[str] = None
        regionFreeFraction: Optional[float] = None
        idleSeconds: float
        secondsSinceSeen: float
        stagedJobId: Optional[str] = None

    bots: list["RobotPool.Bot"]
    queuedJobs: int


RobotPool.model_rebuild()


class Markers(BaseModel):
    markers: list[ArucoMarker]


class Canvases(BaseModel):
    class Item(CanvasConfig):
        """A canvas's full config (as POSTed) plus live per-region occupancy.

        Subclasses ``CanvasConfig`` so the GET response round-trips everything a
        POST accepts — notably ``placement`` and ``general_buffer``, which the old
        hand-rolled shape dropped — and adds the one field that only exists at read
        time: how full each region currently is.
        """

        freeFractionByRegion: dict[str, float]

    canvases: list["Canvases.Item"]


Canvases.model_rebuild()


class ClearedDrawings(BaseModel):
    cleared: int


class EnqueueDrawing(BaseModel):
    commands: list[DrawingCommand]
    exitPose: Optional[Pose] = None
    sourceFilename: Optional[str] = None


class QueuedJobs(BaseModel):
    class Item(BaseModel):
        jobId: str
        commandCount: int
        sourceFilename: Optional[str] = None

    jobs: list["QueuedJobs.Item"]
    count: int


QueuedJobs.model_rebuild()


class ClearedJobs(BaseModel):
    cleared: int
