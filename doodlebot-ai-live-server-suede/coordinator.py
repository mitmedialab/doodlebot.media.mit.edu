"""The robot coordinator: ready pool, job queue, and placement against canvas
occupancy, plus the process-wide ``coordinator`` instance and ``enqueue_drawing``,
through which other modules (e.g. the sketch flow) queue work."""

from __future__ import annotations

import random
import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import (
    Optional,
)

from . import canvas as canvas_engine
from .canvas import (
    Canvas,
    CanvasStore,
    Marker,
    PlacedDrawing,
    Placement,
    Region,
    Stroke,
)
from .canvas_config import DEFAULT_CANVASES, build_canvas
from .commands import ArcCommand, DrawingCommand, LineCommand, Pose
from .exit_pose import compute_exit_pose
from .robot_models import (
    CanvasConfig,
    CheckIn,
    CheckInResponse,
    DrawingJob,
    RobotPool,
    RobotStatus,
)

# --------------------------------------------------------------------------- #
# Coordinator — ready pool, job queue, and placement against canvas occupancy
# --------------------------------------------------------------------------- #


def _span(strokes: list) -> float:
    """Longest side of the strokes' bounding box (mm), or 0 for no ink."""
    pts = [p for stroke in strokes for p in stroke]
    if not pts:
        return 0.0
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    return max(max(xs) - min(xs), max(ys) - min(ys))


@dataclass
class _StagedJob:
    job: DrawingJob
    navigate_to: Pose  # resolved start pose (first ink point + approach heading)
    navigate_from: Pose
    commands: list[DrawingCommand]  # the drawing with its lead-in stripped off
    strokes: list  # the ink in world mm, exactly as the bot will draw it
    exit_pose: Pose  # where the bot goes afterwards; the same pose the record keeps


class _FreeFractions:
    """Per-region free fractions, asked of the engine at most once per canvas.

    Lives for one ``_assign_locked`` pass or one ``snapshot`` — under the lock,
    never between calls. Ranking bots asks for these per candidate per job, and
    each engine call rebuilds the whole canvas, so this saves repeats within the
    pass; ``placed`` drops a canvas's figures the moment its drawings change.
    """

    def __init__(self, coord: "_Coordinator") -> None:
        self._coord = coord
        self._by_canvas: dict[str, dict[str, float]] = {}

    def for_robot(self, robot_name: str) -> Optional[float]:
        canvas = self._coord._store.canvas_for_robot(robot_name)
        region = self._coord._store.region_for_robot(robot_name)
        if canvas is None or region is None:
            return None
        figures = self._by_canvas.get(canvas.id)
        if figures is None:
            figures = canvas_engine.free_fractions(
                canvas, self._coord._drawings.get(canvas.id, [])
            )
            self._by_canvas[canvas.id] = figures
        return figures[region.id]

    def placed(self, canvas: Canvas) -> None:
        self._by_canvas.pop(canvas.id, None)


@dataclass
class _QueuedJob:
    """A queued drawing plus the inputs reused across every placement attempt.

    ``drawing`` is the native (lead-in-stripped) commands and ``heading0`` its
    start heading, both derived once. ``native_span`` is the longest side of the
    native ink's bounding box — the coordinator divides each canvas's
    ``target_footprint_mm`` by it to get the uniform scale that sizes the drawing
    to that canvas (aspect ratio preserved), before the placement search runs.
    """

    job: DrawingJob
    drawing: list[DrawingCommand]
    heading0: float
    native_span: float


@dataclass
class _RobotRecord:
    name: str
    pose: Pose
    status: RobotStatus
    last_seen: float
    ready_since: Optional[float]  # monotonic time the bot entered "ready", else None
    staged: Optional[_StagedJob] = None


class _Coordinator:
    """Thread-safe matchmaker between approved drawings and the ready bot pool."""

    #: Wall-clock ceiling for one ``_assign_locked`` pass, in seconds.
    #:
    #: That pass runs inside the check-in lock, so it delays *every* robot's poll.
    #: Placement is unbounded by nature — a tight canvas means more rotations
    #: searched, more shrink-to-fit steps, more candidate bots — so it is capped
    #: rather than trusted. Whatever it doesn't get to stays queued for the next
    #: check-in, roughly a second later; nothing is dropped.
    assign_budget_s: float = 5.0

    #: Wall-clock ceiling for one *job* within a pass, in seconds.
    #:
    #: Bounds the damage a single awkward drawing can do. Without it, a drawing
    #: that is expensive to fail at (fits nowhere, so every bot runs a full
    #: bisection) would eat the whole pass, every pass, and the jobs behind it
    #: would never be looked at. Exceed this without placing and the job goes to
    #: the back of the queue.
    job_budget_s: float = 1.0

    def __init__(
        self, canvases: list[CanvasConfig], seed: Optional[int] = None
    ) -> None:
        self._lock = threading.Lock()
        self._robots: dict[str, _RobotRecord] = {}
        self._queue: deque[_QueuedJob] = deque()
        self._store = CanvasStore(build_canvas(c) for c in canvases)
        self._job_counter = 0
        self._drawings: dict[str, list[PlacedDrawing]] = {}
        self._rng = random.Random(
            seed
        )  # drives scatter placement (deterministic if seeded)
        self.drawingDictionary: dict[str, list[Stroke]] = {}

    # -- canvas config ------------------------------------------------------ #

    def markers(self) -> list[Marker]:
        with self._lock:
            return self._store.all_markers()

    def markers_for_robot(self, robot_name: str) -> list[Marker]:
        """Markers of the canvas the robot is placed on (empty if unassigned)."""
        with self._lock:
            canvas = self._store.canvas_for_robot(robot_name)
            return list(canvas.markers) if canvas is not None else []

    def canvases(self) -> list[Canvas]:
        with self._lock:
            return self._store.all()

    def drawings(self, canvas_id: str) -> list[PlacedDrawing]:
        """A snapshot of the drawings placed on ``canvas_id`` (empty if none)."""
        with self._lock:
            return list(self._drawings.get(canvas_id, []))

    def set_canvas(self, cfg: CanvasConfig) -> None:
        with self._lock:
            self._store.upsert(build_canvas(cfg))
            self.insert_drawings(cfg.id, cfg.drawings)

    def insert_drawings(self, canvas_id: str, drawings: list[PlacedDrawing]) -> None:
        # Recording them is all it takes: placement rebuilds each region's
        # occupancy from this list, so they're reserved from the next search on.
        self._drawings.setdefault(canvas_id, []).extend(drawings)

    def remove_canvas(self, canvas_id: str) -> None:
        with self._lock:
            self._store.remove(canvas_id)
            self._drawings.pop(canvas_id, None)

    def clear_drawings(self, canvas_id: str) -> int:
        with self._lock:
            if canvas_id not in self._drawings:
                raise KeyError(canvas_id)
            count = len(self._drawings[canvas_id])
            # Emptying the record frees the space too: occupancy is derived from it.
            self._drawings[canvas_id] = []
            return count

    # -- enqueue (on approval) ---------------------------------------------- #

    def next_job_id(self) -> str:
        with self._lock:
            self._job_counter += 1
            return f"job_{int(time.time())}_{self._job_counter}"

    def enqueue(self, job: DrawingJob) -> None:
        # Derive the placement inputs once; they're reused across every attempt
        # this job makes while queued. Strip the lead-in so we place only the ink
        # and have the bot navigate straight to the first ink point. ``native_span``
        # lets each canvas scale the drawing to its own target footprint size.
        _lead_in, drawing, _p0, heading0 = canvas_engine.split_lead_in(job.commands)
        native_span = _span(canvas_engine.commands_to_strokes(drawing))
        queued = _QueuedJob(
            job=job,
            drawing=drawing,
            heading0=heading0,
            native_span=native_span,
        )
        with self._lock:
            self._queue.append(queued)
            self._assign_locked()

    def queued(self) -> list[DrawingJob]:
        """The jobs still waiting for a fitting bot (excludes already-staged ones)."""
        with self._lock:
            return [qj.job for qj in self._queue]

    def clear_queue(self) -> int:
        """Drop all waiting jobs. Does not touch jobs already staged on a bot
        (those have reserved space on a canvas and are mid-delivery)."""
        with self._lock:
            n = len(self._queue)
            self._queue.clear()
            return n

    # -- poll (check-in) ---------------------------------------------------- #

    def check_in(self, req: "CheckIn.Request") -> CheckInResponse:
        now = time.monotonic()
        with self._lock:
            record = self._robots.get(req.name)
            if record is None:
                record = _RobotRecord(
                    name=req.name,
                    pose=req.pose,
                    status=req.status,
                    last_seen=now,
                    ready_since=now if req.status == "ready" else None,
                )
                self._robots[req.name] = record
            else:
                if req.status == "ready" and record.status != "ready":
                    record.ready_since = now
                elif req.status != "ready":
                    record.ready_since = None
                record.pose = req.pose
                record.status = req.status
                record.last_seen = now
            if req.status == "ready" or req.status == "locating":
                # Not drawing any more, so stop treating it as a live obstacle.
                # ``pop`` with a default rather than indexing: a bot that has never
                # drawn has no entry at all, and checking in is the first thing it
                # ever does.
                self.drawingDictionary.pop(req.name, None)

            self._assign_locked()

            region = self._store.region_for_robot(req.name)
            canvas = self._store.canvas_for_robot(req.name)

            if canvas is None:
                print(f"ERROR: No canvas for robot {req.name}")
                return CheckIn.Wait()

            if region is None:
                print(f"ERROR: No region for robot {req.name}")
                return CheckIn.Wait()

            if req.status == "ready" and record.staged is not None:
                staged = record.staged
                record.staged = None
                record.status = "drawing"
                record.ready_since = None
                # Both were worked out when the job was staged (``_assign_locked``).
                self.drawingDictionary[req.name] = staged.strokes
                return CheckIn.Draw(
                    jobId=staged.job.jobId,
                    navigateTo=staged.navigate_to,
                    navigateFrom=staged.navigate_from,
                    commands=staged.commands,
                    exitPose=staged.exit_pose,
                )

            return CheckIn.Wait()

    # -- introspection (admin) ---------------------------------------------- #

    def snapshot(self) -> "RobotPool":
        now = time.monotonic()
        with self._lock:
            free = _FreeFractions(self)
            bots = []
            for r in self._robots.values():
                region = self._store.region_for_robot(r.name)
                bots.append(
                    RobotPool.Bot(
                        name=r.name,
                        status=r.status,
                        pose=r.pose,
                        region=region.id if region else None,
                        regionFreeFraction=free.for_robot(r.name),
                        idleSeconds=(now - r.ready_since) if r.ready_since else 0.0,
                        secondsSinceSeen=now - r.last_seen,
                        stagedJobId=r.staged.job.jobId if r.staged else None,
                    )
                )
            return RobotPool(bots=bots, queuedJobs=len(self._queue))

    def assigned_robot(self, job_id: str) -> Optional[str]:
        """The name of the robot a queued job has landed on, or None if it's
        still waiting for a bot (or unknown).

        A job counts as assigned once it's either staged on a bot (a placement
        was found and the bot will collect it on its next check-in) or already
        recorded as a placed drawing. Callers (e.g. the sketch pipeline) poll this to
        learn when a real Doodlebot has taken the drawing."""
        with self._lock:
            for record in self._robots.values():
                if record.staged is not None and record.staged.job.jobId == job_id:
                    return record.name
            for placed_list in self._drawings.values():
                for placed in placed_list:
                    if placed.job_id == job_id:
                        return placed.robot_name
            return None

    def robot_ready(self, robot_name: str) -> bool:
        """Whether ``robot_name`` is checked in, ready, idle, and has a region to
        draw in — i.e. a drawing pinned to it could be staged right now. Used by the
        admin test-draw flow to fail fast rather than queue a job for a bot that
        can't take it."""
        with self._lock:
            record = self._robots.get(robot_name)
            return (
                record is not None
                and record.status == "ready"
                and record.staged is None
                and self._store.region_for_robot(robot_name) is not None
            )

    def color_for_robot(self, robot_name: str) -> str:
        region = self._store.region_for_robot(robot_name)
        color = region.color if region is not None else "#FF0000"
        return color if color is not None else "#FF0000"

    def free_fractions(self, canvas_id: str) -> dict[str, float]:
        """How empty each region of ``canvas_id`` is, keyed by region id.

        Raises ``KeyError`` for an unknown canvas."""
        with self._lock:
            canvas = self._store.get(canvas_id)
            if canvas is None:
                raise KeyError(canvas_id)
            return canvas_engine.free_fractions(
                canvas, self._drawings.get(canvas_id, [])
            )

    def occupancy(self, canvas_id: str, region_id: str) -> canvas_engine.Occupancy:
        """The grids a placement in that region would be searched against right
        now, robots mid-drawing included. For debugging and visualization.

        Raises ``KeyError`` for an unknown canvas or region."""
        with self._lock:
            canvas = self._store.get(canvas_id)
            if canvas is None:
                raise KeyError(canvas_id)
            region = next((r for r in canvas.regions if r.id == region_id), None)
            if region is None:
                raise KeyError(region_id)
            return canvas_engine.occupancy(
                canvas,
                region,
                self._drawings.get(canvas_id, []),
                active=self.drawingDictionary,
            )

    # -- internals ---------------------------------------------------------- #

    def scale_commands(self, commands, scale):
        scaled = []

        for cmd in commands:
            if cmd.kind == "line":
                scaled.append(
                    LineCommand(
                        kind="line",
                        distance=cmd.distance * scale,
                        penDown=cmd.penDown,
                    )
                )

            elif cmd.kind == "arc":
                scaled.append(
                    ArcCommand(
                        kind="arc",
                        radius=cmd.radius * scale,
                        degrees=cmd.degrees,
                    )
                )

            else:  # spin
                scaled.append(cmd)

        return scaled

    def _assign_locked(self) -> None:
        """Place as many queued jobs as possible onto ready bots. Caller holds lock.

        For each queued job we consider every ready bot that has a region and no
        job already staged, ranked best-first (most idle, then most canvas free),
        and run a placement search in that bot's region. The first bot whose
        region can fit the drawing gets it: we record the drawing (which reserves
        its space for every later search) and stage the resolved start pose for
        delivery on that bot's next check-in. Jobs that currently fit nowhere stay
        queued (a region only fills up, so they wait for a different ready bot —
        re-tried on every check-in).

        Each search sees the canvas as it is at that moment — ``_drawings`` and
        ``drawingDictionary`` — so a drawing placed earlier in this pass, and the
        bot that will draw it, are already obstacles to the next one. Nothing is
        cached across searches, so nothing needs invalidating.

        This runs inside the check-in lock, so it is on the critical path of every
        robot's poll. Two budgets keep it bounded (see ``assign_budget_s``/
        ``job_budget_s``): the pass stops starting new work once it's out of time,
        and a job that eats its own budget without placing goes to the *back* of
        the queue so it can't starve everything behind it. Both are checked between
        units of work, so the real ceiling is the budget plus whatever search was
        already running.
        """

        if not self._queue:
            return

        started = time.monotonic()
        deadline = started + self.assign_budget_s
        free = _FreeFractions(self)  # for ranking candidate bots

        still_queued: deque[_QueuedJob] = deque()
        deferred: deque[_QueuedJob] = deque()  # blew their budget — go to the back
        while self._queue:
            if time.monotonic() >= deadline:
                break  # out of time; whatever's left in _queue is simply untried

            qj = self._queue.popleft()
            placed = False
            job_deadline = min(deadline, time.monotonic() + self.job_budget_s)

            candidates = [
                r
                for r in self._robots.values()
                if r.status == "ready"
                and r.staged is None
                and self._store.region_for_robot(r.name) is not None
            ]
            # A pinned job (admin test-draw) may only land on its target bot — never
            # rerouted to another ready bot. If that bot isn't among the candidates
            # (not ready, mid-draw, or regionless) the job simply stays queued.
            if qj.job.robotName is not None:
                candidates = [r for r in candidates if r.name == qj.job.robotName]
            candidates.sort(key=lambda r: self._score(r, free), reverse=True)

            for bot in candidates:
                if time.monotonic() >= job_deadline:
                    break  # this job has had its turn; the rest of the queue waits
                region = self._store.region_for_robot(bot.name)
                canvas = self._store.canvas_for_robot(bot.name)
                assert region is not None
                assert canvas is not None
                # Scale the drawing to this canvas's target footprint size (up or
                # down, aspect ratio preserved), then place it — shrinking below
                # the target only as far as needed if it won't fit here. The search
                # rotates the ink for a tighter fit; that rotation rides on the
                # approach heading, so the drawing commands are sent unchanged.
                placement, scaled_commands = self._place_scaled(
                    region, canvas, qj, deadline=job_deadline
                )
                if placement is None:
                    continue  # won't fit even at min scale — try another bot

                staged_angle = qj.heading0 + placement.angle_deg

                _, navigateFrom = canvas_engine.commands_to_strokes_with_pose(
                    scaled_commands,
                    Pose(
                        x=placement.anchor_x,
                        y=placement.anchor_y,
                        headingDegrees=staged_angle,
                    ),
                )

                drawing_strokes = self.replay_to_world(
                    commands=scaled_commands,
                    start_x=placement.anchor_x,
                    start_y=placement.anchor_y,
                    heading_deg=staged_angle,
                )
                # Computed once, here: the record below and the bot (on its next
                # check-in) get this same pose.
                exit_pose = compute_exit_pose(drawing_strokes, canvas.markers, region)

                bot.staged = _StagedJob(
                    job=qj.job,
                    navigate_to=Pose(
                        x=placement.anchor_x,
                        y=placement.anchor_y,
                        headingDegrees=staged_angle,
                    ),
                    navigate_from=Pose(
                        x=navigateFrom.x,
                        y=navigateFrom.y,
                        headingDegrees=navigateFrom.headingDegrees,
                    ),
                    commands=scaled_commands,
                    strokes=drawing_strokes,
                    exit_pose=exit_pose,
                )

                # Recording the drawing is what reserves its space, and marking the
                # bot as drawing it makes it an obstacle to its neighbours — both
                # from the very next search, including later in this pass.
                self.add_drawing(
                    canvas.id,
                    qj.job.jobId,
                    bot.name,
                    scaled_commands,
                    placement,
                    qj.heading0,
                    exit_pose,
                )
                self.drawingDictionary[bot.name] = drawing_strokes
                free.placed(canvas)

                placed = True
                break

            if placed:
                continue
            if candidates and time.monotonic() >= job_deadline:
                # Had somewhere to try, spent its whole budget, still homeless. Send
                # it to the back so the jobs behind it get a turn — otherwise a
                # drawing that is merely expensive to *fail* at would monopolise
                # every pass forever. The ``candidates`` test matters: a job with no
                # ready bot didn't burn anything, it just had nowhere to go, and
                # demoting it for that would shuffle the queue on every idle poll.
                deferred.append(qj)
            else:
                still_queued.append(qj)

        # Order out: tried-and-didn't-fit first (unchanged relative order), then
        # anything we never got to, then the jobs that timed out.
        still_queued.extend(self._queue)
        still_queued.extend(deferred)
        self._queue = still_queued

    def _score(self, record: _RobotRecord, free: _FreeFractions) -> tuple[float, float]:
        idle = time.monotonic() - record.ready_since if record.ready_since else 0.0
        return (idle, free.for_robot(record.name) or 0.0)

    def replay_to_world(
        self, commands, start_x: float, start_y: float, heading_deg: float
    ):
        """Mirror the robot: run the (lead-in-stripped) commands from the given start
        pose and return pen-down polylines in global mm. This deliberately re-derives
        the ink from the wire message, so the recorded strokes — which are what
        reserve the drawing's space — are exactly what the bot draws."""
        return canvas_engine.replay_to_world(commands, start_x, start_y, heading_deg)

    def _place_scaled(
        self,
        region: Region,
        canvas: Canvas,
        qj: "_QueuedJob",
        scale_tol: float = 0.02,
        max_iters: int = 12,
        deadline: Optional[float] = None,
    ) -> tuple[Optional[Placement], list]:
        """Place the drawing at this region's target footprint size, shrinking only
        if it won't fit. Returns ``(placement, scaled_commands)``, or
        ``(None, drawing)`` if even ``min_footprint_scale`` of the target won't fit
        (the caller leaves the job queued rather than drawing an illegible speck).

        One call into the engine (``canvas_engine.place``), which runs the whole
        search: the target size first, then a bisection on the scale until it's
        within ``scale_tol`` (``max_iters`` is a hard backstop). It sees every
        drawing on the canvas and every robot drawing right now, as they are at
        this moment.

        ``deadline`` (a ``time.monotonic`` stamp) stops the bisection early. The
        full-size attempt always runs — it's the common case and the reason we're
        here — but the refinement is the expendable part: giving up returns the
        best fit found so far, a real placement, just possibly smaller than one more
        step would have found.
        """
        placement = canvas_engine.place(
            canvas,
            region,
            self._drawings.get(canvas.id, []),
            qj.drawing,
            qj.heading0,
            qj.native_span,
            active=self.drawingDictionary,
            # Drawn from the coordinator's own RNG, so a seeded coordinator
            # places deterministically.
            seed=self._rng.getrandbits(64),
            budget_s=None if deadline is None else deadline - time.monotonic(),
            scale_tol=scale_tol,
            max_iters=max_iters,
        )
        if placement is None:
            return None, qj.drawing
        return placement, self.scale_commands(qj.drawing, placement.scale)

    def add_drawing(
        self,
        canvas_id: str,
        job_id: str,
        robot_name: str,
        commands: list,
        placement: Placement,
        heading0: float,
        exit_pose: Pose | None,
    ) -> None:
        # The reserved footprint is the ink at orientation ``heading0 + angle``
        # (the lead-in heading baked into the strokes, plus the placement search's
        # rotation) — the same heading the robot is told to approach with. Replay
        # at that heading so the recorded strokes match the committed occupancy and
        # what the bot actually draws; using ``angle`` alone drops ``heading0`` and
        # swings the drawing off its real pose.
        world_heading = heading0 + placement.angle_deg
        world_strokes = self.replay_to_world(
            commands,
            placement.anchor_x,
            placement.anchor_y,
            world_heading,
        )
        if canvas_id not in self._drawings:
            self._drawings[canvas_id] = []
        if exit_pose:
            self._drawings[canvas_id].append(
                PlacedDrawing(
                    job_id=job_id,
                    robot_name=robot_name,
                    anchor_x=placement.anchor_x,
                    anchor_y=placement.anchor_y,
                    angle_deg=world_heading,
                    commands=commands,
                    strokes=world_strokes,
                    exit_pose_x=exit_pose.x,
                    exit_pose_y=exit_pose.y,
                    exit_pose_deg=exit_pose.headingDegrees,
                )
            )
        else:
            self._drawings[canvas_id].append(
                PlacedDrawing(
                    job_id=job_id,
                    robot_name=robot_name,
                    anchor_x=placement.anchor_x,
                    anchor_y=placement.anchor_y,
                    angle_deg=world_heading,
                    commands=commands,
                    strokes=world_strokes,
                    exit_pose_x=0,
                    exit_pose_y=0,
                    exit_pose_deg=0,
                )
            )


# Single process-wide coordinator. Other modules (e.g. moderation on approval)
# enqueue work through `enqueue_drawing`.
coordinator = _Coordinator(DEFAULT_CANVASES)


def enqueue_drawing(
    commands: list[DrawingCommand],
    exit_pose: Optional[Pose] = None,
    source_filename: Optional[str] = None,
    robot_name: Optional[str] = None,
) -> DrawingJob:
    """Queue a vectorized drawing for placement on the next-best ready bot.

    Intended to be called from the approval flow once a combined sketch has been
    vectorized into drawing commands. Where the drawing physically lands (region,
    rotation, offset) is decided by the placement search at assignment time.

    ``robot_name`` pins the job to one specific bot (admin test-draw); the drawing
    is then only ever placed on that bot, never rerouted. Omit it for the normal
    next-best-ready-bot selection.
    """

    job = DrawingJob(
        jobId=coordinator.next_job_id(),
        commands=commands,
        exitPose=exit_pose or None,
        sourceFilename=source_filename,
        robotName=robot_name,
    )
    coordinator.enqueue(job)
    print(f"[robots] queued {job.jobId} ({len(commands)} commands)")
    return job
