"""Server configuration: environment-driven settings and tunables."""

import os
from pathlib import Path

# The image model is reached through Parley, MIT's OpenAI-compatible gateway
# (https://parley-docs.mit.edu): the OpenAI SDK, pointed at Parley's base URL.
PARLEY_API_KEY = os.environ.get("PARLEY_API_KEY", "")
PARLEY_BASE_URL = os.environ.get("PARLEY_BASE_URL", "https://parley.api.mit.edu/v1")
ADMIN_TOKEN = os.environ.get("ADMIN_TOKEN", "test")


# ===========================================================================
# Sketch flow: sketch intake -> admin approval -> trio combine -> vectorize
# -> robot dispatch (sketches.py, manager.py, pipeline.py)
# ===========================================================================

# --- Tunables --------------------------------------------------------------

# How many approved sketches make a trio that gets combined + vectorized.
TRIO_SIZE = 3

# How many independent combine+vectorize runs are offered to the admin per trio.
# The admin picks the best of these. Fixed at 2 to match the two-option shape of
# Admin.Vectorization.SSEPayload.command_options — bump both together if changed.
VECTORIZATION_OPTIONS = 2

# Cap on how many combine (COMBINE_MODEL) calls may be in flight at once, across
# every trio. OpenAI enforces per-minute rate limits (RPM / images-per-minute,
# tiered by usage) rather than a hard concurrency cap; a global gate keeps bursts
# under those limits, and the retry-with-backoff below absorbs the occasional 429
# that still slips through. Each trio issues VECTORIZATION_OPTIONS calls, so
# without this the in-flight count is 2 x (concurrent trios), unbounded. Default
# 50 suits a Tier 5 org (whose image limits are in the thousands/min); lower it
# on smaller tiers via the env var.
MAX_CONCURRENT_COMBINES = int(os.environ.get("MAX_CONCURRENT_COMBINES", "50"))

# Retry-with-backoff around the combine call, for rate-limit (429) and transient
# server/connection errors. On each retry we wait an exponentially-growing delay
# with full jitter (or the server's Retry-After, if given), capped at
# COMBINE_BACKOFF_MAX. The gate slot is released while backing off so a rate-
# limited call doesn't hold up others. Set retries to 0 to disable.
COMBINE_MAX_RETRIES = int(os.environ.get("COMBINE_MAX_RETRIES", "5"))
COMBINE_BACKOFF_BASE = float(os.environ.get("COMBINE_BACKOFF_BASE", "1.0"))
COMBINE_BACKOFF_MAX = float(os.environ.get("COMBINE_BACKOFF_MAX", "30.0"))

# How long (seconds) the first member of a partially-formed trio may wait before
# the trio is topped up with a randomly-chosen, previously-approved sketch from
# the same session, so a quiet session doesn't leave a pair waiting forever.
# Only applies once the group has at least two real members, and only if the
# session already has an approved sketch to borrow (see Manager._fill_stale_group).
TRIO_FILL_AFTER = float(os.environ.get("TRIO_FILL_AFTER", "30.0"))

# Sessions whose token starts with this prefix run without a curator: every
# sketch is approved on submission, and of the VECTORIZATION_OPTIONS produced per
# trio the one with the fewest drawing commands is chosen automatically. The
# session must still be active (see /admin/sessions). Empty disables auto mode.
AUTO_SESSION_PREFIX = os.environ.get("AUTO_SESSION_PREFIX", "auto")

# The image model, quality + prompt used to combine a trio into one drawing.
# Parley's image endpoint takes "openai/"-prefixed names: gpt-image-2,
# gpt-image-2.6-flare or gpt-image-2.6-sunburst. gpt-image-2 at "low" is the
# cheapest option for now (assumed, not checked against Parley's prices).
COMBINE_MODEL = "openai/gpt-image-2"
COMBINE_QUALITY = "low"

# TEMPORARY (see combine.py): what gets drawn in place of the real combine, until
# Parley can take the sketches as input. It keeps COMBINE_PROMPT's rules for a
# robot pen, so the vectorizer gets something drawable.
COMBINE_TEST_PROMPT = """\
A simple, cheerful sun drawn as minimalist line art: a circle with a few straight \
rays, on a clean white background. Use at most 6 smooth, continuous black strokes \
of consistent weight. No shading, fill, texture, text or tiny details."""
COMBINE_PROMPT = """\
Create an imaginative, evocative doodle on a clean white background using simple, continuous black strokes. Draw inspiration from the three provided seed doodles, incorporating or reinterpreting their visual elements in unexpected and creative ways.

You have complete creative freedom to move beyond the original subjects. Rather than simply combining the three drawings, consider inventing an entirely new subject, scene, creature, or abstract composition, subtly weaving elements from the seeds into the larger design.

Aim for a whimsical, charming, and expressive result that feels like a thoughtfully designed piece of minimalist line art. Favor **clean, smooth, flowing lines, graceful curves, elegant simplicity, and an open composition with plenty of negative space.** The drawing can be polished and precise rather than deliberately imperfect or sketchy. Its charm should come from the creativity and expressiveness of the forms, not from irregular or wobbly strokes.

**Drawing constraints (essential for robotic pen plotting):**

- Use **at most 6 separate pen strokes** across the entire drawing. Prefer long, continuous strokes that flow through multiple elements without lifting the pen.
- Every stroke should consist of large, smooth curves or straight lines. Avoid sharp turns, zigzags, wiggles, tiny marks, and intricate details.
- Spirals should complete no more than one turn.
- If depicting a face, use at most 3 short strokes for its features, counted within the 6-stroke limit.
- No individual detail or feature should be smaller than **one-tenth of the drawing's total width**.
- Avoid dense overlapping lines, excessive spirals, and tightly packed shapes. Favor broad gestures and open, spacious forms.
- Use **consistent black line weight**, with smooth, deliberate contours. Avoid artificial roughness, shaky lines, sketch textures, or decorative imperfections.
- Ensure that each stroke follows a natural, continuous path that a physical pen could realistically trace without lifting, retracing, or making abrupt directional changes.

The final drawing should feel cohesive, intentional, and visually refined, balancing simplicity with imagination. Prioritize **visual poetry, originality, and emotional character** over literal representation of the seed doodles.

Think of the drawing as a piece of elegant minimalist continuous-line art created by a tabletop drawing robot: **a handful of beautifully composed, fluid gestures that suggest something much richer than the lines themselves.**

The goal is not to imitate the roughness of a child's drawing, but to preserve its **playfulness, spontaneity, and imaginative freedom** while achieving the clean execution of a skilled line artist."""

# Robot dispatch: after vectorization, the drawing is enqueued for a real
# Doodlebot (see release/coordinator.py). The client sits in "robot-selection" until
# a bot actually picks the job up; we poll the coordinator for that.
ROBOT_POLL_INTERVAL = float(os.environ.get("ROBOT_POLL_INTERVAL", "1.0"))
# How long to wait for a bot to claim the drawing before completing anyway. The
# job stays queued in the coordinator regardless, so a bot coming online later
# still draws it — this only bounds how long the *client* waits before its
# screen advances. Set to 0 to wait indefinitely for a real assignment.
ROBOT_ASSIGN_TIMEOUT = float(os.environ.get("ROBOT_ASSIGN_TIMEOUT", "120.0"))

HEARTBEAT = 15.0  # seconds between SSE keep-alive comments

# Retries around the (network/CPU-bound) combine + vectorize work.
PIPELINE_ATTEMPTS = 2

# Presigned-URL redirects for /resource (see get_resource). We mint a URL valid
# for PRESIGN_TTL and cache it per resource, so repeated requests for the same
# blob redirect to the *same* S3 URL — letting a browser reuse its cached bytes.
# We stop handing out a cached URL (and cap the redirect's own max-age) once it's
# within PRESIGN_REFRESH_MARGIN of expiry, so a client never follows a dead URL.
PRESIGN_TTL = int(os.environ.get("PRESIGN_TTL", "7200"))  # 2h
PRESIGN_REFRESH_MARGIN = int(os.environ.get("PRESIGN_REFRESH_MARGIN", "600"))

# Local data directory. Image blobs (served resources + combined debug
# snapshots) live in S3 via storage.py; only per-sketch meta JSON, the active
# sessions and the gallery cutoff stay on local disk, here.
# In Docker this path must be bind-mounted (see compose.yml), or the data is
# lost when the container is recreated.
DATA_DIR = Path(os.environ.get("DATA_DIR", "data"))
SKETCH_META_DIR = DATA_DIR / "sketches"  # per-sketch JSON: state + event log
# (created by Manager on startup, not at import, so importing config is side-effect free)

# The admin-configured active session tokens live here (JSON: {"sessions": [...]}).
# Unlike in-flight pipeline state, this is durable *config*, so it is loaded on
# startup and rewritten on every change — it survives restarts.
SESSIONS_FILE = DATA_DIR / "sessions.json"

# When the admin last cleared the public gallery feed (JSON: {"cleared_at": "<iso>"}).
# The per-sketch event logs stay on disk to keep per-client replay working, so this
# durable cutoff is how a clear survives a restart: on load, only sketches created
# after it re-seed the gallery's replay history (see Manager._load_from_disk).
HISTORY_CLEARED_FILE = DATA_DIR / "gallery_history_cleared_at.json"
