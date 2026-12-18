"""DoodleBot AI-Live server — the sketch flow's HTTP routes, and the process-wide
Manager instance they drive.

A production implementation of the backend modelled on the hand-written test
server (the one that exercised the re-worked SvelteKit client). It contributes
the same four routes and speaks the same wire protocol, but replaces the test
server's fakery with the real pipeline:

  * sketch/vectorization image blobs are persisted to S3 (storage.py) and served
    via presigned-URL redirects; only per-sketch meta JSON stays on local disk;
  * every submitted sketch is held for a **human admin** to approve before it can
    group — this is the moderation gate that keeps inappropriate drawings out;
  * approved sketches are grouped into per-session trios *incrementally* — a
    submitter is told about each companion the moment it appears, rather than
    waiting for the whole trio to complete; a pair left waiting longer than
    TRIO_FILL_AFTER is topped up with a random earlier sketch from its session;
  * a completed trio is combined into a single drawing by COMBINE_MODEL and that
    result is vectorized into robot-drawable strokes; that vectorization is then
    held for the **admin** to approve (and optionally simplify) before it is
    served back to every member of the trio and dispatched to a robot;
  * sessions named with AUTO_SESSION_PREFIX skip the admin entirely: sketches
    are approved on submission and the vectorization with the fewest commands
    is chosen automatically.

Routes (the client-facing four match the test server), exported on ``router`` and
mounted by release/app.py alongside the robot and page routes:

  GET  /client                 -> { "client": "<uuid>" }
  POST /sketch                 -> { "sketch": "<sha256>" }   (body: client + data URL)
  GET  /resource/{resource_id} -> the sketch PNG or the vectorization SVG
  GET  /events?client=<id>     -> text/event-stream of SSEPayload objects
  GET  /events/all             -> public text/event-stream of every SSEPayload
  GET  /events/all/clear        -> clear the gallery feed's replay backlog (admin)

Admin routes (gated by ``require_admin``; a separate admin front-end drives them):

  GET  /admin/events           -> text/event-stream of items awaiting approval
  POST /admin/sketch           -> record an admin's verdict on a sketch
  POST /admin/vectorization    -> choose a vectorization's final commands
  GET  /admin/sessions         -> the active session tokens
  POST /admin/sessions         -> replace the active session tokens
  POST /admin/test-draw        -> make a robot draw a canned calibration shape

DESIGN NOTE (admin as resource locators): like ``ClientSSEPayload``'s ids, the
``sketch_id`` and ``vectorization_id`` the admin stream hands out are opaque
locators. The admin echoes one back on its response endpoint and the server
resolves it to the exact pending entity — no session state on the admin side.

Design decisions worth revisiting are collected in DESIGN NOTE comments
throughout.
"""

# Module layout: config (tunables) -> sketch_models (wire + domain types) ->
# retry / drawing (pure functions) -> pipeline / resources ->
# manager (all live state) -> sketches (HTTP surface + the Manager instance).

from __future__ import annotations

import asyncio
import uuid
from typing import AsyncIterator

from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import RedirectResponse, Response, StreamingResponse

from .commands import build_test_shape
from .common import SuccessResponse, require_admin
from .config import HEARTBEAT
from .coordinator import coordinator, enqueue_drawing
from .manager import Manager
from .sketch_models import Admin, ClientResponse, SketchRequest, SketchResponse

# --- routes ----------------------------------------------------------------
#
# DESIGN NOTE (mounting): these are contributed as a router, mounted by
# release/app.py next to the v1 routes. CORS is applied app-wide in app.py
# (restricted to the deployed front-end origin), so nothing CORS-related lives
# here. The four paths below don't collide with any existing v1 path.

router = APIRouter()

manager = Manager()


@router.get("/client", response_model=ClientResponse)
async def request_client() -> ClientResponse:
    """Mint a fresh client id. uuid4 is 122 bits of randomness, so a collision
    is astronomically unlikely and no manager-side uniqueness check is needed."""
    return ClientResponse(client=uuid.uuid4().hex)


@router.post("/sketch", response_model=SketchResponse)
async def store_sketch(request: SketchRequest) -> SketchResponse:
    """Accept a sketch submission. A ``status`` of "inactive session" in the
    response means the submission's ``session`` wasn't active and nothing was
    stored; otherwise the sketch entered the moderation pipeline."""
    return await manager.store_sketch(request.client, request.session, request.sketch)


@router.get("/resource/{resource_id}")
async def get_resource(resource_id: str) -> Response:
    """Redirect to a presigned S3 URL rather than proxying the bytes, so the
    server never streams blob traffic. The redirect is cacheable only for as long
    as its target URL stays valid (see ResourceCatalogue.redirect); the S3 object
    itself carries an immutable, year-long Cache-Control so the browser caches the
    bytes under that URL."""
    redirect = manager.catalogue.redirect(resource_id)
    if redirect is None:
        raise HTTPException(status_code=404, detail="unknown resource")
    url, max_age = redirect
    return RedirectResponse(
        url,
        status_code=307,
        headers={"Cache-Control": f"public, max-age={max_age}"},
    )


@router.get("/events")
async def events(
    request: Request, client: str = Query(..., description="client id")
) -> StreamingResponse:
    """SSE feed for one client: replayed history first, then live updates."""
    queue = manager.subscribe(client)

    async def stream() -> AsyncIterator[str]:
        try:
            yield ": connected\n\n"
            while True:
                if await request.is_disconnected():
                    break
                try:
                    data = await asyncio.wait_for(queue.get(), timeout=HEARTBEAT)
                except asyncio.TimeoutError:
                    yield ": keep-alive\n\n"  # comment frame; ignored by EventSource
                    continue
                yield f"data: {data}\n\n"
        finally:
            manager.unsubscribe(client, queue)

    return StreamingResponse(
        stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.get("/events/all")
async def events_all(request: Request) -> StreamingResponse:
    """Public SSE feed of every client's ClientSSEPayloads, for a gallery view.

    No auth and no client scoping — anyone may listen, and the frames are the same
    ClientSSEPayloads pushed to the per-client feeds. On connect, the full history
    of every client's events is replayed first, then live updates follow."""
    queue = manager.subscribe_all()

    async def stream() -> AsyncIterator[str]:
        try:
            yield ": connected\n\n"
            while True:
                if await request.is_disconnected():
                    break
                try:
                    data = await asyncio.wait_for(queue.get(), timeout=HEARTBEAT)
                except asyncio.TimeoutError:
                    yield ": keep-alive\n\n"  # comment frame; ignored by EventSource
                    continue
                yield f"data: {data}\n\n"
        finally:
            manager.unsubscribe_all(queue)

    return StreamingResponse(
        stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.api_route("/events/all/clear", methods=["GET", "POST"])
async def clear_events_all(request: Request) -> Response:
    """Clear the public gallery feed's replay backlog. Admin-only.

    Exposed over GET so an admin can trigger it by navigating
    to /events/all/clear?token=<ADMIN_TOKEN> in a browser. The clear is durable —
    a snapshot backlog won't come back after a restart. Live subscribers keep
    streaming; only the history replayed to future connections is emptied."""
    require_admin(request)
    dropped = manager.clear_all_history()
    return Response(
        f"Cleared {dropped} event(s) from the gallery history feed.\n",
        media_type="text/plain",
    )


# --- admin routes ----------------------------------------------------------
#
# DESIGN NOTE (admin auth): all three routes are gated by require_admin (from
# .common), so they share the X-Admin-Token header / ?token= query auth the v1
# admin flow uses. The admin front-end is built separately; these endpoints are
# its whole contract.


@router.get("/admin/events")
async def admin_events(request: Request) -> StreamingResponse:
    """SSE feed of everything awaiting an admin verdict: on connect, a snapshot of
    the current backlog (pending sketches, then pending vectorizations), then live
    items as they appear. Each frame is a JSON payload discriminated by ``type``
    ("sketch" | "vectorization")."""
    require_admin(request)
    queue = manager.subscribe_admin()

    async def stream() -> AsyncIterator[str]:
        try:
            yield ": connected\n\n"
            while True:
                if await request.is_disconnected():
                    break
                try:
                    data = await asyncio.wait_for(queue.get(), timeout=HEARTBEAT)
                except asyncio.TimeoutError:
                    yield ": keep-alive\n\n"  # comment frame; ignored by EventSource
                    continue
                yield f"data: {data}\n\n"
        finally:
            manager.unsubscribe_admin(queue)

    return StreamingResponse(
        stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.post("/admin/sketch", response_model=SuccessResponse)
async def admin_resolve_sketch(
    request: Request, payload: Admin.Sketch.Request
) -> SuccessResponse:
    """Record an admin's verdict on a pending sketch. The ``sketch_id`` locates
    the sketch; the ``status`` becomes the client's status (approved → grouping;
    innapropriate/complex → terminal)."""
    require_admin(request)
    manager.resolve_sketch(payload.sketch_id, payload.status)
    return SuccessResponse()


@router.post("/admin/vectorization", response_model=SuccessResponse)
async def admin_resolve_vectorization(
    request: Request, payload: Admin.Vectorization.Request
) -> SuccessResponse:
    """Record the admin's chosen (and optionally trimmed) command list for a
    pending vectorization. Idempotent: a duplicate/second-admin resolve is a no-op.
    Returns immediately; the render + robot dispatch runs in the background."""
    require_admin(request)
    manager.resolve_vectorization(payload)
    return SuccessResponse()


@router.get("/admin/sessions", response_model=Admin.Sessions.Config)
async def admin_get_sessions(request: Request) -> Admin.Sessions.Config:
    """Return the current set of active session tokens (sorted)."""
    require_admin(request)
    return Admin.Sessions.Config(sessions=manager.get_active_sessions())


@router.post("/admin/sessions", response_model=Admin.Sessions.Config)
async def admin_set_sessions(
    request: Request, payload: Admin.Sessions.Config
) -> Admin.Sessions.Config:
    """Replace the active session set with ``payload.sessions`` (send the complete
    desired list — this is a wholesale replace, not a merge). Persisted to disk and
    effective immediately for new submissions. Returns the stored set (sorted)."""
    require_admin(request)
    manager.set_active_sessions(payload.sessions)
    return Admin.Sessions.Config(sessions=manager.get_active_sessions())


@router.post("/admin/test-draw", response_model=Admin.TestDraw.Response)
async def admin_test_draw(
    request: Request, payload: Admin.TestDraw.Request
) -> "Admin.TestDraw.Response":
    """Make a robot draw a canned calibration shape, to check a newly-online bot can
    render a vectorization without running a real sketch through the whole pipeline.

    With ``robot`` set, the drawing is pinned to that bot: it must be ready or the
    request fails with 409, and it's never rerouted to a different bot. Without it,
    the normal placement search picks the next-best ready bot. Either way the shape
    is scaled to the target region's footprint at placement time."""
    require_admin(request)
    if payload.robot is not None and not coordinator.robot_ready(payload.robot):
        raise HTTPException(
            status_code=409, detail=f"robot '{payload.robot}' is not ready"
        )
    commands = build_test_shape(payload.shape)
    # enqueue runs the placement search (blocking) — hop off the event loop, as the
    # real vectorization dispatch does.
    job = await asyncio.to_thread(
        enqueue_drawing, commands, None, f"test-{payload.shape}", payload.robot
    )
    return Admin.TestDraw.Response(
        job_id=job.jobId,
        shape=payload.shape,
        robot=coordinator.assigned_robot(job.jobId),
    )
