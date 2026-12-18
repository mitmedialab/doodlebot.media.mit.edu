"""Robot coordination — the polling protocol between Doodlebots and the server.

See the architecture and state-machine diagrams in the repo README. Each bot runs
a **Locate → Poll → Draw** loop and the server is the matchmaker:

1. **Locate** — the bot fetches the known global positions of the aruco markers
   (`GET /api/robots/markers`), detects which ones its camera can see, and solves
   for its own pose in the shared global frame.
2. **Poll** — roughly once a second the bot checks in (`POST /api/robots/checkin`)
   reporting its `name`, `pose` and `status`. The server answers either ``wait``
   (nothing to draw) or ``draw`` (where to *navigate*, what to *draw*, how to
   *exit*).
3. **Draw** — the bot drives to the job's start pose, runs the drawing commands,
   follows the exit path off the canvas, then loops back to Locate.

Unlike a naive design, the **server owns the canvas model**: every canvas, its
markers, its regions (one region per robot), and — crucially — the list of
drawings already on each canvas, so a new drawing never overlaps an existing one.
When a bot is handed a job the coordinator runs a placement search (rotation +
offset) in that bot's region, records the drawing, and returns the resulting
start pose. The search itself is the stateless Rust engine behind ``canvas.py``
(it rebuilds occupancy from the drawings list on every call); this module is the
HTTP surface. The wire types live in ``robot_models.py`` and ``commands.py``,
the matchmaking in ``coordinator.py``.
"""

from __future__ import annotations

from typing import (
    Optional,
)

from fastapi import APIRouter, HTTPException, Request

from .canvas_config import placement_settings
from .commands import Point
from .common import require_admin
from .coordinator import coordinator, enqueue_drawing
from .robot_models import (
    ArucoMarker,
    CanvasConfig,
    Canvases,
    CheckIn,
    CheckInResponse,
    ClearedDrawings,
    ClearedJobs,
    DrawingJob,
    EnqueueDrawing,
    Markers,
    PlacementSettings,
    QueuedJobs,
    RegionConfig,
    RobotPool,
)

router = APIRouter()


@router.get("/api/robots/markers")
async def get_markers(robot: Optional[str] = None) -> Markers:
    """Locate step: the known global positions of aruco markers.

    Without ``robot`` returns every canvas's markers. With ``?robot=<name>`` it
    returns only the markers of the canvas that robot is placed on (the canvas
    owning the region assigned to it), so a bot localizes against its own canvas
    alone. An unknown or unassigned robot yields an empty list.
    """
    markers = (
        coordinator.markers_for_robot(robot)
        if robot is not None
        else coordinator.markers()
    )
    return Markers(
        markers=[
            ArucoMarker(
                id=m.id,
                position=Point(x=m.x, y=m.y),
                sizeMm=m.size_mm,
                yawRadians=m.yaw,
            )
            for m in markers
        ]
    )


@router.post("/api/robots/checkin")
async def checkin(payload: CheckIn.Request) -> CheckInResponse:
    """Poll step: report pose/status, receive ``wait`` or a ``draw`` job."""
    return coordinator.check_in(payload)


@router.get("/api/robots/canvases")
async def get_canvases(request: Request) -> Canvases:
    """Admin: the configured canvases (full config) with live per-region occupancy."""
    require_admin(request)
    items: list[Canvases.Item] = []
    for c in coordinator.canvases():
        drawings = coordinator.drawings(c.id)
        # Placement is shared across a canvas's regions; recover it from the first
        # (or fall back to defaults for a region-less canvas).
        placement = (
            placement_settings(c.regions[0].config)
            if c.regions
            else PlacementSettings()
        )
        items.append(
            Canvases.Item(
                id=c.id,
                width=c.width,
                height=c.height,
                general_buffer=c.general_buffer,
                markers=[
                    ArucoMarker(
                        id=m.id,
                        position=Point(x=m.x, y=m.y),
                        sizeMm=m.size_mm,
                        yawRadians=m.yaw,
                    )
                    for m in c.markers
                ],
                regions=[
                    RegionConfig(
                        id=r.id,
                        x=r.x,
                        y=r.y,
                        width=r.width,
                        height=r.height,
                        robot=r.robot,
                        color=r.color,
                    )
                    for r in c.regions
                ],
                placement=placement,
                drawings=drawings,
                freeFractionByRegion=coordinator.free_fractions(c.id),
            )
        )
    return Canvases(canvases=items)


@router.delete("/api/robots/canvases/{canvas_id}")
async def delete_canvas(canvas_id: str, request: Request) -> None:
    """Admin: delete a canvas by id."""
    require_admin(request)
    try:
        coordinator.remove_canvas(canvas_id)
    except KeyError:
        raise HTTPException(status_code=404, detail=f"Canvas '{canvas_id}' not found")


@router.delete("/api/robots/canvases/{canvas_id}/drawings")
async def clear_drawings(canvas_id: str, request: Request) -> ClearedDrawings:
    """Admin: clear all placed drawings from a canvas (also frees the occupancy)."""
    require_admin(request)
    try:
        cleared = coordinator.clear_drawings(canvas_id)
    except KeyError:
        raise HTTPException(status_code=404, detail=f"Canvas '{canvas_id}' not found")
    print(f"[robots] cleared {cleared} drawing(s) from canvas '{canvas_id}'")
    return ClearedDrawings(cleared=cleared)


@router.post("/api/robots/canvases")
async def post_canvas(payload: CanvasConfig, request: Request) -> CanvasConfig:
    """Admin: register or replace a canvas definition (resets its occupancy)."""
    require_admin(request)
    coordinator.set_canvas(payload)
    print(f"[robots] canvas '{payload.id}' configured ({len(payload.regions)} regions)")
    return payload


@router.get("/api/robots")
async def list_robots(request: Request) -> RobotPool:
    """Admin: inspect the ready pool, region occupancy, and queued-job depth."""
    require_admin(request)
    return coordinator.snapshot()


@router.post("/api/robots/jobs")
async def post_job(payload: EnqueueDrawing, request: Request) -> DrawingJob:
    """Admin: manually enqueue a drawing job (also the internal approval hook)."""
    require_admin(request)
    if not payload.commands:
        raise HTTPException(status_code=400, detail="No drawing commands")
    return enqueue_drawing(
        commands=payload.commands,
        exit_pose=payload.exitPose,
        source_filename=payload.sourceFilename,
    )


@router.get("/api/robots/jobs")
async def list_jobs(request: Request) -> QueuedJobs:
    """Admin: inspect the jobs still waiting to be placed on a bot."""
    require_admin(request)
    jobs = coordinator.queued()
    return QueuedJobs(
        jobs=[
            QueuedJobs.Item(
                jobId=j.jobId,
                commandCount=len(j.commands),
                sourceFilename=j.sourceFilename,
            )
            for j in jobs
        ],
        count=len(jobs),
    )


@router.delete("/api/robots/jobs")
async def clear_jobs(request: Request) -> ClearedJobs:
    """Admin: drop all waiting jobs (does not cancel jobs already staged on a bot)."""
    require_admin(request)
    cleared = coordinator.clear_queue()
    print(f"[robots] cleared {cleared} queued job(s)")
    return ClearedJobs(cleared=cleared)
