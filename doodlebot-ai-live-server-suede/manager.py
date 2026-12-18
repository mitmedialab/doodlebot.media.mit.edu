"""The Manager: the single owner of all live sketch-flow state."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import random
import time
import uuid
from datetime import datetime, timezone
from typing import Any, Coroutine

from fastapi import HTTPException
from pydantic import BaseModel

from .commands import DrawingCommand
from .config import (
    AUTO_SESSION_PREFIX,
    ROBOT_ASSIGN_TIMEOUT,
    ROBOT_POLL_INTERVAL,
    TRIO_FILL_AFTER,
    TRIO_SIZE,
    VECTORIZATION_OPTIONS,
)
from .coordinator import coordinator, enqueue_drawing
from .drawing import _render_commands_svg
from .feeds import Feed, ReplayFeed
from .pipeline import combine_and_vectorize
from .resources import ResourceCatalogue
from .sketch_models import (
    _LOADABLE_STATES,
    Admin,
    Client,
    ClientSSEPayload,
    Sketch,
    SketchResponse,
    SketchStatus,
    _Group,
    _PendingVectorization,
)
from .sketch_store import SketchStore


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _is_auto_session(session: str) -> bool:
    """Whether ``session`` runs without a curator (see AUTO_SESSION_PREFIX)."""
    return bool(AUTO_SESSION_PREFIX) and session.startswith(AUTO_SESSION_PREFIX)


def _decode_data_url(data_url: str) -> tuple[str, bytes]:
    """Split a ``data:<mime>;base64,<payload>`` URL into (mime, bytes)."""
    if not data_url.startswith("data:"):
        raise HTTPException(status_code=400, detail="sketch must be a data URL")
    header, _, encoded = data_url.partition(",")
    if not encoded:
        raise HTTPException(status_code=400, detail="malformed data URL")
    mime = header[len("data:") :].split(";")[0] or "application/octet-stream"
    try:
        body = base64.b64decode(encoded)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=400, detail="invalid base64 payload") from exc
    return mime, body


class Manager:
    """Single source of truth for clients, their sketches, servable resources,
    and the cross-client grouping of approved sketches into trios.

    DESIGN NOTE (durability): sketch metadata and event logs persist to local
    disk; served image blobs persist to S3 (storage.py). So ``/resource`` and the
    reconnect replay survive a restart. What does NOT survive a restart is
    *in-flight pipeline execution* — a sketch caught mid-combine won't resume on
    its own. Restarts should be rare; a durable job queue (or moving the pipeline
    onto a worker + DB) is the recommended next step.
    """

    def __init__(self) -> None:
        # Local-disk records: sketch metas, active sessions, gallery cutoff.
        self.store = SketchStore()
        self.clients: dict[str, Client] = {}
        self.sketches: dict[str, Sketch] = {}
        # Servable resources + their presigned-URL cache (see resources.py).
        self.catalogue = ResourceCatalogue()
        # The trio currently being assembled for each session (sketches from
        # different sessions never mix). A new one is started as soon as the
        # previous one fills. See _forming_group.
        self._forming: dict[str, _Group] = {}
        # Keep strong references to background tasks so they aren't GC'd.
        self._tasks: set[asyncio.Task[None]] = set()
        # The public "all clients" feed (see subscribe_all). Every ClientSSEPayload
        # emitted for any client is published here too, so a gallery can watch the
        # whole system. Unauthenticated: anyone may listen. Its replay history is
        # seeded from disk at load, so a fresh gallery connection is backfilled.
        self.all_feed = ReplayFeed()
        # Durable cutoff for the gallery feed: an admin "clear" stamps this with the
        # current time, and only sketches created after it re-seed all_feed on
        # load. Empty ⇒ never cleared, replay everything. Loaded in _load_from_disk.
        self._history_cleared_at: str = ""
        # -- admin approval state --------------------------------------------
        # The admin feed (see subscribe_admin). A fresh connection is replayed the
        # current backlog below, then fed live notifications.
        self.admin_feed = Feed()
        # Sketches parked in "approval-pending", keyed by id, awaiting a verdict.
        self.pending_sketches: dict[str, Sketch] = {}
        # Combined vectorizations awaiting a verdict, keyed by their locator id.
        self.pending_vectorizations: dict[str, _PendingVectorization] = {}
        # Locator ids of vectorizations already resolved, so a duplicate/second-
        # admin resolve is an idempotent no-op rather than a 404. Ids are short
        # hex strings and trios are infrequent, so this set stays tiny.
        self.resolved_vectorizations: set[str] = set()
        # Admin-configured active session tokens. A sketch is accepted only if its
        # submission's session is in here. Loaded from disk below.
        self.active_sessions: set[str] = set()
        self._load_from_disk()

    # -- startup recovery ---------------------------------------------------

    def _load_from_disk(self) -> None:
        """Rebuild the served resources and each client's sketch history so
        reconnecting clients can be replayed after a restart.

        The resource catalogue is enumerated from S3 (blocking, but this runs at
        construction time before the event loop is serving)."""
        self.catalogue.load()
        self.active_sessions = self.store.load_sessions()
        self._history_cleared_at = self.store.load_history_cutoff()

        # Oldest first so each client's sketch_ids stay in submission order.
        for sketch in self.store.load_sketches():
            if sketch.state not in _LOADABLE_STATES:
                continue
            self.sketches[sketch.id] = sketch
            self.ensure_client(sketch.client_id).sketch_ids.append(sketch.id)
            # Seed the public feed's replay log in the same sketch-by-sketch order
            # the per-client replay uses, so a gallery is backfilled after a
            # restart just as a reconnecting client is. Sketches from before the
            # last admin "clear" are skipped so a clear survives a restart.
            if (
                not self._history_cleared_at
                or sketch.created > self._history_cleared_at
            ):
                for payload in sketch.events:
                    self.all_feed.publish(payload.encode())  # no subscribers yet

    # -- gallery history + sessions ------------------------------------------

    def clear_all_history(self) -> int:
        """Clear the public gallery feed's replay backlog and persist a durable
        cutoff so the clear survives a restart. Returns how many frames were
        dropped. Live subscribers already connected keep streaming; only the
        history replayed to *future* connections is emptied.

        The per-sketch event logs are left intact (per-client replay still needs
        them) — the cutoff is what keeps those pre-clear events out of the gallery
        feed on the next load."""
        self._history_cleared_at = _now()
        self.store.save_history_cutoff(self._history_cleared_at)
        return self.all_feed.clear_history()

    def is_active_session(self, session: str) -> bool:
        """Whether a submission's session token is currently active. An empty or
        unknown token is never active (so a sketch without a valid session link is
        rejected rather than erroring)."""
        return bool(session) and session in self.active_sessions

    def get_active_sessions(self) -> list[str]:
        return sorted(self.active_sessions)

    def set_active_sessions(self, sessions: list[str]) -> None:
        """Replace the active session set wholesale (the admin sends the complete
        desired list) and persist it. Blank tokens are dropped. Only gates *new*
        submissions — sketches already in the pipeline are unaffected."""
        self.active_sessions = {s for s in sessions if s}
        self.store.save_sessions(self.active_sessions)

    # -- clients ------------------------------------------------------------

    def ensure_client(self, client_id: str) -> Client:
        client = self.clients.get(client_id)
        if client is None:
            client = Client(id=client_id)
            self.clients[client_id] = client
        return client

    def subscribe(self, client_id: str) -> "asyncio.Queue[str]":
        """Register a live SSE subscriber and pre-load it with the client's
        replayed history. Synchronous (no awaits) so the snapshot + registration
        is atomic against concurrently-emitted live events."""
        client = self.ensure_client(client_id)
        return client.feed.subscribe(
            payload.encode()
            for sketch_id in client.sketch_ids
            for payload in self.sketches[sketch_id].events
        )

    def unsubscribe(self, client_id: str, queue: "asyncio.Queue[str]") -> None:
        client = self.clients.get(client_id)
        if client is not None:
            client.feed.unsubscribe(queue)

    # -- public "all clients" feed ------------------------------------------

    def subscribe_all(self) -> "asyncio.Queue[str]":
        """Register a live subscriber to the public feed of every client's events,
        pre-loaded with the full replayed history. Synchronous (no awaits) so the
        history snapshot + registration is atomic against concurrently-emitted live
        events — no frame is dropped or double-delivered across the handoff.

        The feed is public (no client scoping, no auth) and carries the same
        ClientSSEPayloads as the per-client feeds — nothing about *which* client
        they belong to. Replay frames are pre-encoded, so a connect (or an
        EventSource auto-reconnect) copies them straight in without re-serializing.
        """
        return self.all_feed.subscribe()

    def unsubscribe_all(self, queue: "asyncio.Queue[str]") -> None:
        self.all_feed.unsubscribe(queue)

    # -- admin feed ---------------------------------------------------------

    def subscribe_admin(self) -> "asyncio.Queue[str]":
        """Register a live admin SSE subscriber, pre-loaded with everything that
        currently needs a verdict. Synchronous (no awaits) so the backlog snapshot
        + registration is atomic against concurrently-emitted pending items.

        Replay is a snapshot of the *outstanding* work — pending sketches then
        pending vectorizations — not a full history: once an item is resolved it
        no longer concerns the admin, so a reconnecting admin only sees what's
        still open."""
        backlog = [self._sketch_payload(s) for s in self.pending_sketches.values()]
        backlog += [p.admin_payload() for p in self.pending_vectorizations.values()]
        return self.admin_feed.subscribe(p.model_dump_json() for p in backlog)

    def unsubscribe_admin(self, queue: "asyncio.Queue[str]") -> None:
        self.admin_feed.unsubscribe(queue)

    def _notify_admin(self, payload: BaseModel) -> None:
        """Fan an admin payload out to every live admin feed."""
        # Both admin payload types carry a ``type`` discriminator ("sketch" /
        # "vectorization") so one feed can interleave them.
        self.admin_feed.publish(payload.model_dump_json())

    # -- sketches -----------------------------------------------------------

    async def store_sketch(
        self, client_id: str, session: str, data_url: str
    ) -> SketchResponse:
        """Validate the submission's session, then (if active) persist the sketch
        and kick off its pipeline. Returns the sha256 content id, plus a
        ``status`` of "inactive session" when the session gate rejected it.

        The session check comes first and, on failure, short-circuits before any
        state is created or any blob is uploaded — an inactive session never
        touches storage, the admin queue, or the submitter stats. Idempotent for a
        re-submitted identical sketch."""
        content_type, body = _decode_data_url(data_url)
        sketch_id = hashlib.sha256(body).hexdigest()

        if not self.is_active_session(session):
            # Rejected up front — no client/sketch/resource state is created, so a
            # bad-session flood can't fill storage or the admin queue.
            return SketchResponse(sketch=sketch_id, status="inactive session")

        client = self.ensure_client(client_id)

        if sketch_id in self.sketches:
            # Same content submitted again — hand back the existing id untouched.
            return SketchResponse(sketch=sketch_id)

        # Reserve the sketch synchronously (before any await) so two concurrent
        # identical submissions dedup to one pipeline rather than racing.
        sketch = Sketch(
            id=sketch_id, client_id=client_id, created=_now(), session=session
        )
        self.sketches[sketch_id] = sketch
        client.sketch_ids.append(sketch_id)

        # The sketch PNG is itself a servable resource, addressed by its hash.
        # Upload off the event loop (S3 PUT is blocking). The POST only returns
        # after this completes, so by the time the client has the id and requests
        # /resource, the blob is registered and live.
        await asyncio.to_thread(self.catalogue.store, body, content_type)

        # The creation event materialises the pipeline on the client. (A live
        # submission already created it eagerly and treats this as a no-op; a
        # reconnecting client needs it to rebuild the model.)
        self._emit(sketch, ClientSSEPayload(sketch=sketch_id))
        if _is_auto_session(session):
            # No curator for this session: approve on the spot. Never reaches the
            # admin feed.
            self._apply_verdict(sketch, "approved")
        else:
            self._request_sketch_approval(sketch)
        return SketchResponse(sketch=sketch_id)

    # -- event emission -----------------------------------------------------

    def _emit(self, sketch: Sketch, payload: ClientSSEPayload) -> None:
        """Append to the sketch's log, persist, and fan out to live feeds."""
        # Stamp the sketch's session onto every payload here — the single emit
        # choke point — so the session rides along on every client event without
        # each call site having to thread it through.
        payload.session = sketch.session
        sketch.events.append(payload)
        self.store.save_sketch(sketch)
        data = payload.encode()
        owner = self.clients.get(sketch.client_id)
        if owner is not None:
            owner.feed.publish(data)
        # Mirror onto the public "all clients" feed and its replay log. Same
        # encoded payload; no client identity is added — whatever is on
        # ClientSSEPayload is enough.
        self.all_feed.publish(data)

    # -- sketch approval (admin) -------------------------------------------

    def _request_sketch_approval(self, sketch: Sketch) -> None:
        """Park a freshly-submitted sketch for an admin verdict and notify the
        admin feed. The sketch sits in "approval-pending" (its default state, out
        of the grouping pool) and its owner sees only the creation event until the
        admin decides — so nothing about it reaches the client, not even a status,
        before a human has looked at it.

        DESIGN NOTE (durability): the parked sketch is *not* re-queued to the admin
        after a server restart. The blob and event log persist, but resuming the
        approval hand-off is in-flight pipeline state, which — consistent with the
        combine/robot stages — is not resumed. See the Manager durability note."""
        self.pending_sketches[sketch.id] = sketch
        self._notify_admin(self._sketch_payload(sketch))

    def _sketch_payload(self, sketch: Sketch) -> "Admin.Sketch.SSEPayload":
        """Build the admin SSE payload for a pending sketch, with a fresh snapshot
        of its submitter's stats. Shared by the live notify and the on-connect
        backlog replay so both carry stats and never drift."""
        return Admin.Sketch.SSEPayload(
            type="sketch",
            sketch_id=sketch.id,
            submitter=self._submitter_stats(sketch.client_id),
        )

    def _submitter_stats(self, client_id: str) -> "Admin.Sketch.SubmitterStats":
        """Count a client's sketches by verdict, right now. Cheap (a client has
        few sketches) and computed at send time, so the numbers are a point-in-time
        snapshot rather than a live-updating figure."""
        client = self.clients.get(client_id)
        sketch_ids = client.sketch_ids if client is not None else []
        pending = approved = complex_ = innapropriate = 0
        for sketch_id in sketch_ids:
            sketch = self.sketches.get(sketch_id)
            verdict = sketch.verdict if sketch is not None else None
            if verdict is None:
                pending += 1
            elif verdict == "approved":
                approved += 1
            elif verdict == "complex":
                complex_ += 1
            elif verdict == "innapropriate":
                innapropriate += 1
        return Admin.Sketch.SubmitterStats(
            submitted=len(sketch_ids),
            pending=pending,
            approved=approved,
            rejected_complex=complex_,
            rejected_innapropriate=innapropriate,
        )

    def resolve_sketch(self, sketch_id: str, status: SketchStatus) -> None:
        """Apply an admin's verdict on a pending sketch. Synchronous (no awaits)
        so admit-to-trio is atomic against other approvals on the event loop.

        The verdict becomes the client's ``status``: "approved" moves the sketch
        into the grouping pool exactly as the old auto-classifier did; the
        "innapropriate"/"complex" verdicts are terminal — the client learns why
        and the sketch never groups."""
        sketch = self.sketches.get(sketch_id)
        if sketch is None:
            raise HTTPException(status_code=404, detail="unknown sketch")
        if self.pending_sketches.pop(sketch_id, None) is None:
            # Already resolved — by another admin, or a duplicate of this request.
            # First write wins: this is an idempotent no-op, not an error, and it
            # leaves the existing verdict/state untouched. (No await runs before
            # the pop above, so concurrent resolves can't both pass it.)
            return
        self._apply_verdict(sketch, status)

    def _apply_verdict(self, sketch: Sketch, status: SketchStatus) -> None:
        """Record a verdict (from the admin, or automatic for an auto session) and
        act on it. Synchronous so admit-to-trio stays atomic on the event loop."""
        # Record the verdict (drives the submitter stats) before anything else.
        sketch.verdict = status

        if status != "approved":
            # Terminal. Keep it in "approval-pending" (out of the pool); the client
            # learns the verdict via the status field.
            self._emit(sketch, ClientSSEPayload(sketch=sketch.id, status=status))
            return

        sketch.state = "approved"
        self._emit(sketch, ClientSSEPayload(sketch=sketch.id, status="approved"))

        # DESIGN NOTE (incremental grouping): admit the newly-approved sketch to
        # its session's forming trio right now. Everyone already waiting learns
        # about it immediately, and it learns about them — this is the "pair the
        # moment there's more than one" behaviour the test server flagged as a TODO.
        group = self._forming_group(sketch.session)
        if group.admit(sketch):
            self._launch(group)
        elif len(group.members) >= 2:
            # A pair is now waiting: arm the top-up timer (a no-op if the trio
            # fills naturally first).
            self._spawn(self._fill_when_stale(group))

    # -- trio formation -----------------------------------------------------

    def _forming_group(self, session: str) -> _Group:
        group = self._forming.get(session)
        if group is None:
            group = self._forming[session] = _Group(self, session)
        return group

    def _launch(self, group: _Group) -> None:
        """Retire a full group from formation and start combining it."""
        if self._forming.get(group.session) is group:
            del self._forming[group.session]
        self._spawn(self._combine(group))

    async def _fill_when_stale(self, group: _Group) -> None:
        """Wait until the group's first member has waited TRIO_FILL_AFTER, then
        try to top it up."""
        assert group.started is not None
        delay = group.started + TRIO_FILL_AFTER - time.monotonic()
        if delay > 0:
            await asyncio.sleep(delay)
        self._fill_stale_group(group)

    def _fill_stale_group(self, group: _Group) -> None:
        """Complete a still-forming group with randomly-chosen sketches already
        approved in the same session (e.g. members of earlier trios), so its
        members stop waiting on fresh submissions. If the session has nothing to
        borrow yet, leave the group alone — the next approval will complete it.

        Synchronous, so the staleness check and the fill are atomic against a
        concurrent approval joining the same group."""
        if self._forming.get(group.session) is not group or group.full:
            return  # already filled naturally (and launched), or superseded
        in_trio = set(group.trio_ids)
        candidates = [
            s.id
            for s in self.sketches.values()
            if s.session == group.session
            and s.verdict == "approved"
            and s.id not in in_trio
            and self.catalogue.has(s.id)
        ]
        if not candidates:
            return
        needed = TRIO_SIZE - len(group.trio_ids)
        borrowed = random.sample(candidates, min(needed, len(candidates)))
        print(f"[sketches] topping up stale trio {group.members} with {borrowed}")
        if group.fill(borrowed):
            self._launch(group)

    # -- pipeline orchestration --------------------------------------------

    async def _combine(self, group: _Group) -> None:
        """Combine a full trio into VECTORIZATION_OPTIONS independent drawings and
        vectorize each. In a curated session both options go to the admin to
        choose from, and the trio's clients stay in "combining" until the admin
        picks; in an auto session the option with the fewest commands is chosen
        and finalized straight away."""
        trio_ids = list(group.trio_ids)
        trio_resources = [self.catalogue.get(sid) for sid in trio_ids]

        try:
            # Two independent combine+vectorize runs (the image model is
            # non-deterministic, so the same trio yields two distinct options).
            # Run them concurrently; both must succeed to offer a real choice.
            options = await asyncio.gather(
                *(
                    combine_and_vectorize(trio_resources)
                    for _ in range(VECTORIZATION_OPTIONS)
                )
            )
        except Exception as exc:  # noqa: BLE001
            # DESIGN NOTE (failure surface): the wire protocol has no "failed"
            # status, so a hard failure here currently leaves the trio stuck in
            # "combining" on the client. We log loudly; adding an error status
            # (a client-side change) is the recommended fix.
            print(f"[sketches] combine pipeline failed for {trio_ids}: {exc}")
            return

        # The locator is a fresh, non-content-addressed id: the served SVG doesn't
        # exist yet (the commands are still to be chosen), so the id is minted up
        # front and the blob is filled in under it once chosen.
        pending = _PendingVectorization(
            id=uuid.uuid4().hex,
            trio_ids=trio_ids,
            member_ids=list(group.members),
            command_options=list(options),
        )
        if _is_auto_session(group.session):
            await self._finalize_vectorization(
                pending, min(pending.command_options, key=len)
            )
        else:
            self._request_vectorization_approval(pending)

    # -- vectorization choice (admin) --------------------------------------

    def _request_vectorization_approval(self, pending: _PendingVectorization) -> None:
        """Park a combined trio's vectorization options for the admin's choice and
        notify the admin feed with both option sets plus the source trio. The trio
        stays in "combining" — no ``vectorization`` reaches any client until the
        admin chooses."""
        self.pending_vectorizations[pending.id] = pending
        self._notify_admin(pending.admin_payload())

    def resolve_vectorization(self, req: "Admin.Vectorization.Request") -> None:
        """Record the admin's chosen (and possibly trimmed) command list for a
        pending vectorization. Synchronous and fast: the actual finalize (render +
        store + robot dispatch, which can block for a robot assignment) runs as a
        background task so the admin's HTTP call returns immediately.

        Every response is a drawable vectorization — there is no reject path.

        Idempotent under concurrent admins: the first resolve wins and the rest are
        no-ops. No await runs before the pop, so two concurrent resolves can't both
        take the pending entry; a later one finds it already resolved and returns
        without re-finalizing (so the drawing isn't dispatched twice)."""
        pending = self.pending_vectorizations.pop(req.vectorization_id, None)
        if pending is None:
            if req.vectorization_id in self.resolved_vectorizations:
                # Already resolved — first write wins, this is a no-op.
                return
            raise HTTPException(status_code=404, detail="unknown vectorization")
        self.resolved_vectorizations.add(req.vectorization_id)
        self._spawn(self._finalize_vectorization(pending, req.commands))

    async def _finalize_vectorization(
        self, pending: _PendingVectorization, commands: list[DrawingCommand]
    ) -> None:
        """Render the chosen commands to the served SVG, store it under the
        vectorization's locator id, reveal it to every trio member (not to the
        owners of borrowed fillers), and dispatch the drawing to a robot."""
        trio = [self.sketches[sid] for sid in pending.member_ids]

        svg = _render_commands_svg(commands)
        await asyncio.to_thread(
            self.catalogue.store_at, pending.id, svg.encode("utf-8"), "image/svg+xml"
        )

        for sketch in trio:
            sketch.state = "robot-selection"
            self._emit(
                sketch,
                ClientSSEPayload(sketch=sketch.id, vectorization=pending.id),
            )

        # Dispatch the vectorized drawing to the robot pool and wait for a real
        # Doodlebot to claim it before advancing every member to "complete".
        await self._dispatch_to_robot(trio, commands, source=pending.id)

    async def _dispatch_to_robot(
        self, trio: list[Sketch], commands: list[DrawingCommand], source: str
    ) -> None:
        """Enqueue the drawing for placement on a ready bot, then poll the
        coordinator until a bot claims it (bounded by ROBOT_ASSIGN_TIMEOUT).

        DESIGN NOTE (robots): this replaces the test server's hard-coded
        "doughnut" with real dispatch through release/coordinator.py. The low-geometry
        commands are the same ones the bot's renderer consumes; the coordinator
        owns placement (region, rotation, scale) and hands the job to the
        next-best ready bot on its ~1s check-in. RobotKind is currently a single
        "doughnut", so that's what we report; when the pool grows, map the
        assigned bot to its kind here."""
        job = await asyncio.to_thread(enqueue_drawing, commands, None, source)

        # Poll for a real assignment. The job remains queued in the coordinator
        # even past the timeout, so a bot that comes online later still draws it;
        # the timeout only bounds how long the client's screen waits.
        waited = 0.0
        assigned: str | None = None
        while True:
            assigned = coordinator.assigned_robot(job.jobId)
            if assigned is not None:
                break
            if ROBOT_ASSIGN_TIMEOUT and waited >= ROBOT_ASSIGN_TIMEOUT:
                print(
                    f"[sketches] {job.jobId} still unassigned after {waited:.0f}s; "
                    "completing client while it stays queued for the next bot"
                )
                break
            await asyncio.sleep(ROBOT_POLL_INTERVAL)
            waited += ROBOT_POLL_INTERVAL

        if assigned is not None:
            print(f"[sketches] {job.jobId} claimed by robot '{assigned}'")
            for sketch in trio:
                sketch.state = "complete"
                color = coordinator.color_for_robot(assigned)
                self._emit(
                    sketch,
                    ClientSSEPayload(sketch=sketch.id, robot=assigned, color=color),
                )
        else:
            for sketch in trio:
                sketch.state = "complete"
                self._emit(
                    sketch,
                    ClientSSEPayload(sketch=sketch.id, robot="<invalid>"),
                )

    # -- task bookkeeping ---------------------------------------------------

    def _spawn(self, coro: Coroutine[Any, Any, None]) -> None:
        task = asyncio.ensure_future(coro)
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
