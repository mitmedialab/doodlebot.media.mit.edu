"""Live SSE feeds: fan pre-encoded frames out to subscriber queues.

The sketch flow has three kinds of feed, all built on ``Feed``:

  * one per client (``Client.feed``), replaying that client's sketch events;
  * the public "all clients" gallery feed, a ``ReplayFeed`` that keeps every
    frame it has published and replays them to each new subscriber;
  * the admin feed, replaying whatever currently awaits a verdict.

Everything here is synchronous (no awaits). That is what makes ``subscribe``
safe: snapshotting the backlog and registering the queue happen in one step on
the event loop, so no concurrently-published frame is dropped or delivered twice
across the handoff.
"""

from __future__ import annotations

import asyncio
from typing import Iterable


class Feed:
    def __init__(self) -> None:
        self._subscribers: set[asyncio.Queue[str]] = set()

    def subscribe(self, backlog: Iterable[str] = ()) -> asyncio.Queue[str]:
        """A new subscriber queue, pre-loaded with ``backlog`` and then fed live."""
        queue: asyncio.Queue[str] = asyncio.Queue()
        self._subscribers.add(queue)
        for data in backlog:
            queue.put_nowait(data)
        return queue

    def unsubscribe(self, queue: asyncio.Queue[str]) -> None:
        self._subscribers.discard(queue)

    def publish(self, data: str) -> None:
        for queue in self._subscribers:
            queue.put_nowait(data)


class ReplayFeed(Feed):
    """A feed that remembers every published frame and replays the lot to each
    new subscriber. Frames are stored already encoded, so a (re)connect copies
    them straight in without re-serializing."""

    def __init__(self) -> None:
        super().__init__()
        self.history: list[str] = []

    def subscribe(self, backlog: Iterable[str] = ()) -> asyncio.Queue[str]:
        return super().subscribe([*self.history, *backlog])

    def publish(self, data: str) -> None:
        self.history.append(data)
        super().publish(data)

    def clear_history(self) -> int:
        """Forget the replay history (live subscribers keep streaming). Returns
        how many frames were dropped."""
        dropped = len(self.history)
        self.history.clear()
        return dropped
