"""The catalogue of servable resources (sketch PNGs, vectorization SVGs) and the
presigned-URL cache used to redirect /resource requests to S3.

Both maps are private: callers go through the methods below, so the catalogue
and its URL cache can't drift out of step (e.g. a resource re-registered without
the cache knowing).
"""

from __future__ import annotations

import time

from .config import PRESIGN_REFRESH_MARGIN, PRESIGN_TTL
from .storage import StoredResource, storage


class ResourceCatalogue:
    def __init__(self) -> None:
        self._resources: dict[str, StoredResource] = {}
        # Cache of minted presigned URLs: resource_id -> (url, created_monotonic).
        # See redirect() for the refresh/expiry policy.
        self._presigned: dict[str, tuple[str, float]] = {}

    def load(self) -> None:
        """Enumerate the resource catalogue from S3. Blocking, but it runs at
        construction time before the event loop is serving."""
        self._resources = storage.list_resources()

    def has(self, resource_id: str) -> bool:
        return resource_id in self._resources

    def get(self, resource_id: str) -> StoredResource:
        """The stored resource for ``resource_id``; KeyError if unknown."""
        return self._resources[resource_id]

    def redirect(self, resource_id: str) -> tuple[str, int] | None:
        """Resolve a resource to a presigned S3 URL to redirect to, plus the
        max-age (seconds) the redirect itself may be cached for.

        Returns ``None`` for an unknown resource. A URL is reused from the cache
        until it's within PRESIGN_REFRESH_MARGIN of expiry, so repeated requests
        for the same blob point a browser at the same S3 URL (cache-friendly);
        the returned max-age always leaves at least PRESIGN_REFRESH_MARGIN of the
        URL's life, so a cached redirect never resolves to a dead URL.

        generate_presigned_url is a local computation (no network), so this is
        safe to call straight from the event loop."""
        stored = self._resources.get(resource_id)
        if stored is None:
            return None
        now = time.monotonic()
        cached = self._presigned.get(resource_id)
        if cached is None or now - cached[1] >= PRESIGN_TTL - PRESIGN_REFRESH_MARGIN:
            url = storage.presigned_url(stored.key, expires=PRESIGN_TTL)
            self._presigned[resource_id] = (url, now)
            age = 0.0
        else:
            url, created = cached
            age = now - created
        max_age = int(PRESIGN_TTL - PRESIGN_REFRESH_MARGIN - age)
        return url, max(max_age, 0)

    def store(self, body: bytes, content_type: str) -> str:
        """Content-address ``body``, upload it to S3, and register it as
        servable. Returns the resource id (sha256 hex). Idempotent.

        Blocking (S3 PUT) — call it via ``asyncio.to_thread`` from async code."""
        resource_id = storage.put_resource(body, content_type)
        if resource_id not in self._resources:
            self._resources[resource_id] = StoredResource(
                key=storage.resource_key(resource_id, content_type),
                content_type=content_type,
            )
        return resource_id

    def store_at(self, resource_id: str, body: bytes, content_type: str) -> None:
        """Upload ``body`` under a caller-chosen ``resource_id`` and register it as
        servable. Unlike ``store`` the id is *not* the content hash — it's a
        stable locator handed out ahead of the bytes (an admin-approved
        vectorization; see Manager._request_vectorization_approval).

        Blocking (S3 PUT) — call it via ``asyncio.to_thread`` from async code."""
        storage.put_resource_at(resource_id, body, content_type)
        self._resources[resource_id] = StoredResource(
            key=storage.resource_key(resource_id, content_type),
            content_type=content_type,
        )
