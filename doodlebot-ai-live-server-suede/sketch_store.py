"""Local-disk persistence for the sketch flow, under ``DATA_DIR``.

Three kinds of record, all small JSON written synchronously (fine on the event
loop at this size):

  * one file per sketch in ``SKETCH_META_DIR`` — its state and event log, so
    reconnecting clients (and the gallery) can be replayed after a restart;
  * ``SESSIONS_FILE`` — the admin-configured active session tokens;
  * ``HISTORY_CLEARED_FILE`` — when the admin last cleared the gallery feed.

Image blobs are not here; they live in S3 (storage.py / resources.py).
"""

from __future__ import annotations

import json

from .config import HISTORY_CLEARED_FILE, SESSIONS_FILE, SKETCH_META_DIR
from .sketch_models import Sketch


class SketchStore:
    def __init__(self) -> None:
        SKETCH_META_DIR.mkdir(parents=True, exist_ok=True)  # also creates DATA_DIR

    # -- sketches -----------------------------------------------------------

    def load_sketches(self) -> list[Sketch]:
        """Every readable sketch record, oldest first (so each client's sketches
        replay in submission order). Unreadable files are skipped with a log line."""
        sketches: list[Sketch] = []
        for path in sorted(SKETCH_META_DIR.glob("*.json")):
            try:
                sketches.append(Sketch.from_meta(json.loads(path.read_text())))
            except Exception as exc:  # noqa: BLE001
                print(f"[sketches] skipping unreadable sketch meta {path.name}: {exc}")
        return sorted(sketches, key=lambda s: s.created)

    def save_sketch(self, sketch: Sketch) -> None:
        """Write the sketch's current state + event log."""
        (SKETCH_META_DIR / f"{sketch.id}.json").write_text(json.dumps(sketch.to_meta()))

    # -- active sessions ----------------------------------------------------

    def load_sessions(self) -> set[str]:
        """The admin's active session tokens (empty if none saved or unreadable)."""
        if not SESSIONS_FILE.exists():
            return set()
        try:
            return set(json.loads(SESSIONS_FILE.read_text()).get("sessions", []))
        except Exception as exc:  # noqa: BLE001
            print(
                f"[sketches] could not load sessions from {SESSIONS_FILE.name}: {exc}"
            )
            return set()

    def save_sessions(self, sessions: set[str]) -> None:
        SESSIONS_FILE.write_text(json.dumps({"sessions": sorted(sessions)}))

    # -- gallery history cutoff ---------------------------------------------

    def load_history_cutoff(self) -> str:
        """The last gallery-clear timestamp (ISO), or "" if never cleared."""
        if not HISTORY_CLEARED_FILE.exists():
            return ""
        try:
            return json.loads(HISTORY_CLEARED_FILE.read_text()).get("cleared_at", "")
        except Exception as exc:  # noqa: BLE001
            print(
                f"[sketches] could not load history cutoff from {HISTORY_CLEARED_FILE.name}: {exc}"
            )
            return ""

    def save_history_cutoff(self, cleared_at: str) -> None:
        HISTORY_CLEARED_FILE.write_text(json.dumps({"cleared_at": cleared_at}))
