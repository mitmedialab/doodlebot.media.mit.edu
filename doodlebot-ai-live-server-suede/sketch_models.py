"""Sketch-flow wire types (mirroring the client) and the server-side domain model."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal

from pydantic import BaseModel

from .commands import DrawingCommand, TestShape
from .config import TRIO_SIZE
from .feeds import Feed

if TYPE_CHECKING:
    from .manager import Manager


# --- Wire types (must mirror the client's types) ---------------------------

# The admin's moderation verdicts, carried on the client SSE feed's ``status``.
SketchStatus = Literal["approved", "innapropriate", "complex"]
# The synchronous rejection returned from POST /sketch when the submission's
# session token isn't active. Distinct from SketchStatus: it's decided at
# submission time (not by an admin) and never enters the moderation pipeline.
SubmissionRejection = Literal["inactive session"]
RobotKind = Literal["doughnut"]


class ClientSSEPayload(BaseModel):
    """One update pushed to a client over the SSE feed. Matches the client's
    ``SSEPayload`` type exactly, including the (intentional) ``innapropriate``
    spelling. Optional fields are omitted on the wire via ``exclude_none``."""

    sketch: str
    # The session the sketch was submitted under. Stamped onto every payload for a
    # sketch (see Manager._emit) so it rides along on the client feed — the default
    # is only a placeholder for construction and for old persisted events. Always a
    # real token on the wire for a live sketch.
    session: str = ""
    status: SketchStatus | None = None
    companions: list[str] | None = None
    vectorization: str | None = None
    robot: str | None = None
    color: str | None = None

    def encode(self) -> str:
        return self.model_dump_json(exclude_none=True)


class ClientResponse(BaseModel):
    client: str


class SketchRequest(BaseModel):
    client: str
    """The session token the submission was made under (collected by the client
    from its URL). Empty or unknown ⇒ the sketch is rejected as "inactive
    session"; it must match one of the admin's active sessions to be accepted."""
    session: str = ""
    """The image content, as a ``data:image/png;base64,...`` URL exported by the
    client's SketchPad."""
    sketch: str


class SketchResponse(BaseModel):
    sketch: str
    # Set only when the submission was rejected up-front for an inactive session;
    # omitted (None) when the sketch was accepted into the moderation pipeline.
    status: SubmissionRejection | None = None


class Admin:
    class Sketch:
        class SubmitterStats(BaseModel):
            """A snapshot — baked in at the moment the payload is sent, not live —
            of the submitting client's sketch history across the whole system.

            Lets the admin prioritize the queue. The intent is to surface users who
            haven't yet had an honest attempt approved: prefer low ``approved`` and
            low ``pending`` (likely a first-timer waiting on their debut), and treat
            a lone ``rejected_complex`` with little else as worth a quick re-look (a
            user stuck on a too-detailed drawing), while a pile of
            ``rejected_innapropriate`` flags someone likely pushing content through.

            The four buckets partition the client's sketches, so
            ``submitted == pending + approved + rejected_complex +
            rejected_innapropriate``."""

            submitted: int
            """Total sketches this client has ever submitted."""
            pending: int
            """Awaiting an admin verdict (includes the sketch this payload is about)."""
            approved: int
            """Given the "approved" verdict (whether or not they've drawn yet)."""
            rejected_complex: int
            """Rejected with the "complex" verdict (too detailed to combine/vectorize)."""
            rejected_innapropriate: int
            """Rejected with the "innapropriate" verdict (unsafe content)."""

        class SSEPayload(BaseModel):
            type: Literal["sketch"]
            sketch_id: str
            submitter: "Admin.Sketch.SubmitterStats"
            """The submitting client's history, for queue prioritization."""

        class Request(BaseModel):
            """How the admin client responds"""

            sketch_id: str
            status: SketchStatus

    class Vectorization:
        class SSEPayload(BaseModel):
            type: Literal["vectorization"]
            vectorization_id: str

            source_trio: tuple[str, str, str]
            """
            The three source sketch ids the trio was combined from. Each is also a
            /resource/{id} locator for that sketch's PNG, so the admin can judge a
            vectorization against the drawings that produced it.
            """

            command_options: tuple[list[DrawingCommand], list[DrawingCommand]]
            """
            Two independently-combined vectorizations of the same trio. The admin
            picks whichever reads best and trims any unnecessary parts; the chosen
            (and possibly edited) list is returned in the Request.
            """

        class Request(BaseModel):
            """How the admin client responds"""

            vectorization_id: str

            commands: list[DrawingCommand]
            """
            The command list the admin selected (from ``command_options``) and
            optionally trimmed. This is drawable as-is: it is re-vectorized to an
            SVG, stored at ``vectorization_id``, and dispatched to a robot.
            """

    class Sessions:
        class Config(BaseModel):
            """The complete set of active session tokens. A sketch is accepted only
            if its ``session`` matches one of these. Used by both admin session
            endpoints: GET returns the current set, POST replaces it wholesale."""

            sessions: list[str]

    class TestDraw:
        class Request(BaseModel):
            """Ask a robot to draw a canned calibration shape, bypassing the
            sketch→combine→vectorize pipeline — for confirming a newly-online bot
            can render a vectorization."""

            shape: TestShape
            robot: str | None = None
            """Pin the drawing to this specific bot, which must be ready (else the
            request fails and is never rerouted). Omit to use the normal placement
            search over every ready bot."""

        class Response(BaseModel):
            job_id: str
            shape: TestShape
            robot: str | None = None
            """The bot the drawing landed on, if one claimed it synchronously.
            None means it's queued for the next fitting ready bot (only possible on
            the unpinned path — a pinned job is checked ready before enqueue)."""


# Resolve the forward reference to the (nested) SubmitterStats now that Admin
# exists — the annotation couldn't be a bare name across the nested class scope.
Admin.Sketch.SSEPayload.model_rebuild()


# --- Server-side domain model ---------------------------------------------

# The pipeline states a sketch moves through. Mirrors the client's ScreenId.
#
# DESIGN NOTE (states vs companions): a sketch stays "approved" while it waits in
# the grouping pool AND while it accumulates companions one at a time. It only
# flips to "combining" once its trio is full (it has TRIO_SIZE-1 companions).
# The client therefore should treat "combining" as "len(companions) == 2", not
# "companions field present". See _Group.admit().
ServerState = Literal[
    "approval-pending",
    "approved",
    "combining",
    "robot-selection",
    "complete",
]

# States we re-load on startup (all of them). In-flight pipeline states are
# reloaded for replay only — they are NOT resumed. See the DURABILITY note.
_LOADABLE_STATES = {
    "approval-pending",
    "approved",
    "combining",
    "robot-selection",
    "complete",
}


@dataclass
class Sketch:
    id: str
    client_id: str
    created: str
    # The active session this sketch was submitted under. Stamped onto every
    # payload emitted for the sketch (see Manager._emit) so the client feed always
    # carries it. Persisted so it survives a restart.
    session: str = ""
    state: ServerState = "approval-pending"
    # The admin's moderation verdict, or None while still awaiting one. Distinct
    # from `state` (which a rejected sketch leaves at "approval-pending"): this is
    # what tells pending/approved/complex/innapropriate apart, so it drives the
    # submitter stats surfaced to the admin. Persisted so counts survive a restart.
    verdict: "SketchStatus | None" = None
    # The full ordered log of every payload emitted for this sketch, so a
    # reconnecting client can be replayed back to the sketch's current state.
    events: list[ClientSSEPayload] = field(default_factory=list)

    def to_meta(self) -> dict:
        return {
            "id": self.id,
            "client_id": self.client_id,
            "created": self.created,
            "session": self.session,
            "state": self.state,
            "verdict": self.verdict,
            "events": [e.model_dump(exclude_none=True) for e in self.events],
        }

    @classmethod
    def from_meta(cls, meta: dict) -> "Sketch":
        return cls(
            id=meta["id"],
            client_id=meta["client_id"],
            created=meta.get("created", ""),
            session=meta.get("session", ""),
            state=meta.get("state", "approval-pending"),
            verdict=meta.get("verdict"),
            events=[ClientSSEPayload(**e) for e in meta.get("events", [])],
        )


@dataclass
class Client:
    id: str
    # Sketch ids in submission order (oldest first) — the replay order.
    sketch_ids: list[str] = field(default_factory=list)
    # Live SSE feed. A client may briefly have more than one subscriber (e.g. a
    # reconnect racing an old connection's teardown).
    feed: Feed = field(default_factory=Feed)


@dataclass
class _Group:
    """A trio being assembled incrementally out of one session's approved sketches.

    Unlike the test server (which batched three at once), members join one at a
    time. Each join tells the newcomer about everyone already inside, and tells
    everyone already inside about the newcomer — so every member's companion
    list grows to its final size as the trio fills.

    A trio may also be completed with *fillers*: previously-approved sketches
    from the same session, borrowed when the members have waited too long (see
    Manager._fill_stale_group). Fillers are combined like any member and show up
    in the members' companion lists, but they are never notified or advanced —
    their own pipeline already ran."""

    manager: "Manager"
    session: str
    members: list[str] = field(default_factory=list)
    fillers: list[str] = field(default_factory=list)
    # time.monotonic() when the first member joined; drives TRIO_FILL_AFTER.
    started: float | None = None

    @property
    def trio_ids(self) -> list[str]:
        return self.members + self.fillers

    @property
    def full(self) -> bool:
        return len(self.trio_ids) >= TRIO_SIZE

    def admit(self, sketch: Sketch) -> bool:
        """Add ``sketch`` and re-broadcast companion lists. Returns True when the
        trio is now full and should be handed to the combine pipeline."""
        if self.started is None:
            self.started = time.monotonic()
        self.members.append(sketch.id)
        self._announce()
        return self.full

    def fill(self, sketch_ids: list[str]) -> bool:
        """Top the trio up with borrowed ``sketch_ids`` and re-broadcast companion
        lists to the real members. Returns True when the trio is now full."""
        self.fillers.extend(sketch_ids)
        self._announce()
        return self.full

    def _announce(self) -> None:
        full = self.full
        trio = self.trio_ids
        for member_id in self.members:
            member = self.manager.sketches[member_id]
            companions = [other for other in trio if other != member_id]
            # A full companion list means the trio is complete → start combining.
            member.state = "combining" if full else "approved"
            self.manager._emit(
                member, ClientSSEPayload(sketch=member_id, companions=companions)
            )


@dataclass
class _PendingVectorization:
    """A combined trio's vectorization options waiting on the admin's choice.

    Held out of every client's feed until the admin picks a drawing — the admin
    reviews two independently-combined ``command_options`` (against the source
    trio) and returns the chosen, possibly-trimmed list. ``id`` is the stable
    resource locator the served SVG is stored under once chosen.

    ``trio_ids`` is every sketch the drawing was combined from (shown to the
    admin); ``member_ids`` is the subset whose clients are waiting on it — i.e.
    excluding any fillers borrowed from earlier trios."""

    id: str
    trio_ids: list[str]
    member_ids: list[str]
    command_options: list[list[DrawingCommand]]

    def admin_payload(self) -> "Admin.Vectorization.SSEPayload":
        """The admin SSE payload for this vectorization: the source trio's sketch
        ids plus both command options. Shared by the live notify and the
        on-connect backlog replay so the two never drift."""
        trio = self.trio_ids
        options = self.command_options
        return Admin.Vectorization.SSEPayload(
            type="vectorization",
            vectorization_id=self.id,
            source_trio=(trio[0], trio[1], trio[2]),
            command_options=(options[0], options[1]),
        )
