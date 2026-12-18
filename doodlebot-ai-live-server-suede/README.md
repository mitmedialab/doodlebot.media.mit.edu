# Sketch Server

> [!NOTE]
> This folder is a [suede](https://github.com/pmalacho-mit/suede) dependency.

A FastAPI backend for a live, interactive drawing installation. Phones submit
sketches → an admin approves them → approved sketches are grouped into trios and
merged by an AI image model → the merged drawing is vectorized into pen strokes →
an admin approves the strokes → physical **Doodlebot** robots poll the server and
draw the result onto a shared physical canvas without overlapping each other.

The server is the single source of truth: it owns the moderation gate, the AI
combine step, the vectorizer, and a live model of every physical canvas
(including per-region occupancy so two robots never draw over each other).

---

## The big picture

```
 PHONE (client)                       ADMIN (client)
   │ GET /client, POST /sketch          │ GET /admin/events (SSE)
   │ GET /events?client=… (SSE)         │ POST /admin/sketch, /admin/vectorization
   ▼                                    ▼
 sketch ──admin approves──▶ grouped into a trio (per session)
                                        │
                                        ▼  image model via Parley (COMBINE_MODEL)
                                   combined drawing
                                        │
                                        ▼  vectorize (image → line/arc/spin commands)
                       admin approves vectorization ──▶ sent to every trio member
                                        │
                                        ▼
                          robots coordinator (queue + placement)
                                        │  POST /api/robots/checkin (~1 Hz)
                                        ▼
                          DOODLEBOTS draw on the physical canvas
```

Sessions named with the `AUTO_SESSION_PREFIX` prefix (default `auto`) skip the
admin: sketches are approved on submission and the vectorization with the fewest
commands is picked automatically.

---

## Modules

`app.py` is the entry point: it builds the `FastAPI` app and mounts the routers
of `pages.py`, `robots.py` and `sketches.py`. There is no CORS: the pages are
served by this server and call it with relative paths, so every browser request
is same-origin (in dev, Vite proxies the API, see `client/vite.config.ts`).

| Module | Responsibility | Key endpoints |
|---|---|---|
| `sketches.py` | Sketch intake, moderation, trio grouping, combine → vectorize pipeline, client + admin SSE | `GET /client`, `POST /sketch`, `GET /resource/{id}`, `GET /events`, `/events/all`, `/admin/*` |
| `robots.py` | Robot polling protocol and admin endpoints | `GET/POST /api/robots/*`, `POST /api/robots/checkin` |
| `pages.py` | Serves the client's built pages from `release/client/` | `GET /`, `/admin`, `/robots`, … |

Shared code (no routes):

- **`config.py`** — env vars (`PARLEY_API_KEY`, `ADMIN_TOKEN`), and the sketch
  flow's tunables and `data/` paths.
- **`manager.py`** — `Manager`, the single owner of all live sketch-flow state.
- **`sketch_store.py`** — local-disk records under `data/`: sketch metas, active sessions, gallery cutoff.
- **`feeds.py`** — the live SSE feeds (per-client, public gallery with replay, admin).
- **`sketch_models.py`** — sketch-flow wire types (mirroring the client) and domain model.
- **`pipeline.py`** — combine + vectorize a trio into robot drawing commands.
- **`resources.py`** — the catalogue of servable resources and presigned-URL cache.
- **`drawing.py`** — vectorize combined PNGs for the robot; render commands to SVG.
- **`retry.py`** — retry/backoff policy for the OpenAI combine call.
- **`common.py`** — admin auth (`require_admin`) and `SuccessResponse`.
- **`storage.py`** — S3 storage for sketch and vectorization images.
- **`combine.py`** — `Combine.openai_s3`, the call that merges a trio into one image.
- **`llms.py`** — the lazily-constructed OpenAI client.
- **`vectorize.py`** — `run_vectorization`, image → drawing commands.
- **`svg.py`** — renders drawing commands to SVG.
- **`commands.py`** — drawing-command wire types (`line`/`spin`/`arc`), `parse_commands`, canned test shapes.
- **`robot_models.py`** — robot protocol wire types: canvas config, check-in request/response, jobs.
- **`coordinator.py`** — `_Coordinator` (ready pool, job queue, placement) and the process-wide `coordinator`.
- **`canvas_config.py`** — `DEFAULT_CANVASES` and the wire ↔ engine canvas conversions (`build_canvas`, `placement_settings`).
- **`exit_pose.py`** — `compute_exit_pose`: where a bot parks after drawing, clear of the ink and facing a marker.
- **`canvas.py`** — the geometry/occupancy/placement engine (see below).

---

## State & persistence

There is **no database**. State lives in three places:

1. **S3** (`storage.py`) — sketch PNGs, vectorization SVGs and combined images.
   `GET /resource/{id}` redirects to a presigned S3 URL.
2. **Local disk** under `DATA_DIR` (default `data/`) — one JSON file per
   sketch (its state and event log), the active session tokens, and the gallery
   history cutoff. On startup `manager.py` rebuilds its state from these plus the S3
   listing, so the server **needs S3 credentials to start**.
3. **In-memory** — SSE subscribers, pending approvals, and the robot
   coordinator's placed drawings + job queue (`coordinator.py`). The robot state
   resets on restart, which is fine: it models the *current* live session.
   (Drawings can be loaded back with `POST /api/robots/canvases`; their space is
   reserved from the next placement on.)

### Auth

Admin endpoints call `require_admin(req)`, which checks an `X-Admin-Token`
header **or** `?token=` query param against `ADMIN_TOKEN`. The phone-facing sketch
routes, page loads, `GET /api/robots/markers` and `POST /api/robots/checkin`
(the bots have no token) are public.

---

## The robot subsystem (`robots.py`, `coordinator.py` + `canvas.py`)

This is the most involved part. The design principle: **the server owns the
canvas model**, not the bots.

### The bot loop — Locate → Poll → Draw

1. **Locate** — bot fetches known global aruco-marker positions
   (`GET /api/robots/markers`), sees some with its camera, and solves its own
   pose in the shared global frame (mm, x-right, y-down).
2. **Poll** — ~1 Hz `POST /api/robots/checkin` with `{name, status, pose}`. The
   server replies `wait` (nothing to do) or `draw` (a job).
3. **Draw** — bot drives to `navigateTo` (the drawing's first ink point + an
   approach heading), runs `commands`, follows `exitPath` off-canvas, then loops.

### The coordinator (`_Coordinator`, one process-wide singleton)

Thread-safe matchmaker between a **job queue** and the **ready-bot pool**.

- `enqueue_drawing(commands, …)` — called after a combined sketch is vectorized.
  It pre-computes placement inputs once (lead-in split, start heading, the ink's
  native size) and queues the job.
- On every enqueue **and** every check-in, `_assign_locked()` tries to place each
  queued job. For each job it ranks ready bots (most idle, then most free canvas)
  and runs a placement search in that bot's region. First fit wins: it records the
  drawing on the canvas — which is what reserves its space — and **stages** the
  resolved start pose for delivery on the bot's next check-in. Jobs that fit
  nowhere stay queued and are retried later (a region only ever fills up).

Each robot is assigned exactly one **region** of a canvas (one region = one bot's
private area), configured via `DEFAULT_CANVASES` (`canvas_config.py`) or `POST /api/robots/canvases`.

### Placement engine (`canvas.py`) — collision-free packing

The search runs in
[`canvas_placement`](https://github.com/mitmedialab/suede.canvas-placement), a
Rust (PyO3) engine; `canvas.py` holds the canvas data model, the turtle geometry,
and three thin wrappers around it: `place`, `free_fractions` and `occupancy`.

The engine is **stateless**: every call rebuilds a region's occupancy from the
canvas's list of placed drawings (`_Coordinator._drawings`), so that list is the
only record of what space is taken. Recording a drawing reserves it; clearing the
list frees it. Nothing else to keep in sync. The flow:

1. **Strip lead-in** (`split_lead_in`, at enqueue): drop the initial pen-up "drive
   to the first ink" so placement only constrains the actual drawing. Rotation is
   free for a turtle path — rotating the ink just rides on the bot's approach
   heading, so the drawing commands are sent **unchanged**.
2. **Occupancy** (engine): rasterize every drawing in the region (cells within
   `pen_width/2 + clearance` of the ink), grow it by the canvas's
   `general_buffer`, and block what neighbouring robots that are drawing right now
   sweep with their chassis.
3. **Search** (engine): for each candidate rotation, get every collision-free
   offset in one shot via **FFT cross-correlation**, then pick a pose by strategy —
   `origin` (dense, packs toward the corner) or `scatter` (random valid pose,
   organic spread; seeded from the coordinator's RNG). Near a live robot, a pose
   must also pass an exact check of our own chassis sweep.
4. **Size** (engine): try the canvas's `targetFootprintMm` first, then shrink as
   little as needed (down to `minFootprintScale`).

`coordinator.free_fractions(canvas_id)` gives each region's fill for the admin
view; `coordinator.occupancy(canvas_id, region_id)` returns the grids a search
would see, for debugging. `python bench_placement.py --against main` (repo root)
times placement against another branch.

Like the vectorizer, the extension isn't on PyPI: `pyproject.toml` pins each
platform's prebuilt wheel by release URL + sha256. To upgrade, swap the version +
hashes for a newer
[release](https://github.com/mitmedialab/suede.canvas-placement/releases).

> Extension point: the `origin` ranking is a simple heuristic. For tighter
> packing, swap in a contact-point or No-Fit-Polygon score — in the engine's
> search step; the rest of the pipeline is unchanged.

---

## The vectorizer (`vectorize.py`)

`run_vectorization` runs an image through
[`arcline_vectorize`](https://github.com/pmalacho-mit/suede.doodlebot-vectorize),
a Rust (PyO3) port of the original Python `arc_line_vectorization_suede`
pipeline (skeletonize → segment → graph → low/high-geometry vectorize → route
optimize). It returns two command lists — `low_geometry` (consolidated) and
`high_geometry` — plus comparison SVGs. These `DrawingCommand`s
(`line`/`spin`/`arc`) are what `commands.py` parses for the robots, closing the loop from pixels
to pen strokes.

The extension isn't on PyPI: `pyproject.toml` pins each platform's prebuilt
wheel (Linux x86_64/aarch64, macOS) by release URL + sha256, so the Docker build
needs no Rust toolchain. To upgrade, swap the version + hashes for a newer
[release](https://github.com/pmalacho-mit/suede.doodlebot-vectorize/releases).
`svg.py` keeps a pure-Python `commands_to_svg` for re-rendering admin-edited
commands.

---

## Running it

The app reads/writes paths relative to its CWD, so it runs from inside the package
dir as a module (`python -m server.app`), binding `0.0.0.0:5000`.

**Docker (recommended)** — use the `cli.sh` wrapper around `compose.yml`:

```bash
./cli.sh start      # build + (re)start detached (safe on a running stack)
./cli.sh logs       # follow logs
./cli.sh status     # container + port mappings
./cli.sh stop       # tear down container + network
./cli.sh restart    # full reset (down, then start)
```

The container publishes host **5001 → container 5000** (macOS AirPlay squats on
5000). Env vars (`PARLEY_API_KEY`, `ADMIN_TOKEN`, and the S3
settings `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, `AWS_REGION`, `S3_BUCKET`)
are read from the host; `ADMIN_TOKEN` defaults to `test` if unset. `data/` is
bind-mounted for persistence.

The combine step calls its image model through
[Parley](https://parley-docs.mit.edu), MIT's OpenAI-compatible gateway, with the
OpenAI SDK pointed at `PARLEY_BASE_URL` (default `https://parley.api.mit.edu/v1`).
The model and quality are `COMBINE_MODEL` and `COMBINE_QUALITY` in `config.py`.

> **TEMPORARY (test mode):** Parley can't take images as input to an image model
> yet: it has no image edits endpoint, and it strips OpenAI's `image_generation`
> tool from Responses API requests (the response's `tools` comes back `[]`). So
> the combine **ignores the sketches** and draws `COMBINE_TEST_PROMPT` (a sun)
> from text alone, which lets vectorizing, admin review and the robots run for
> real. **Do not deploy this to the live installation:** every trio would become
> the same kind of sun. Once Parley can take the sketches, restore a real combine
> and delete `COMBINE_TEST_PROMPT` and this note.

> **TODO (production deploy):** the live server still calls OpenAI directly with
> `OPENAI_API_KEY`. When deploying the version that uses Parley, in
> `doodlebot.media.mit.edu/docker/compose.yml`:
>
> - add `PARLEY_API_KEY: ${PARLEY_API_KEY:-}` to `environment:` and set it on the
>   host (e.g. in the `.env` next to that file), **in the same deploy as the new
>   code**. Otherwise every combine fails with an authentication error;
> - remove `OPENAI_API_KEY` from `environment:` (unused now, but misleading).
>
> After deploying, run one trio through and check it combines. Then delete this
> note.

> **TODO (production deploy):** the live server is started from
> `doodlebot.media.mit.edu/docker/compose.yml`, not this repo's `compose.yml`. When
> deploying the version that renamed `v2_data/` → `data/`, in that file's `volumes:`:
>
> - change the container side of the data mount from `/app/server/v2_data` to
>   `/app/server/data` (the host folder can keep its `v2_data` name), **in the same
>   deploy as the new code**. Otherwise the server writes to an unmounted folder,
>   starts with no sessions, and loses everything when the container is recreated;
> - remove the old v1 mounts (`presets.json`, `combined`, `pending`, `sketches`).
>
> After deploying, check the sketch count under the data folder is unchanged and the
> admin page still shows the active sessions. Then delete this note.

### Front-end pages

The HTML ships with the server. The client's source lives in the top-level
`client/` folder of this repository's `main` branch. Every page is a route in
`client/src/routes/`, at the same address in dev and on the server: the Svelte
pages (`/`, `/admin`, `/gallery`), and the robots and viewer pages, which are
hand-written HTML (`robots/robots.html`) served as is by a `+server.ts` next to
them. The images are in `client/static/`, which the build copies as they are.
Its build is committed next to this README in `release/client/`, and `pages.py`
serves `index.html`, `admin.html`, … straight from there (the build writes the
hand-written pages as `robots` and `viewer`, with no extension). Never edit
`release/client/` by hand: each build replaces it entirely.

Every page calls the server that served it, with paths relative to the page
(`./sketch`), so they need no server address and work under a prefix such as
production's `/live/`. To change the front end (from the repo root):

```bash
cd client && npm install   # first time only
npm run dev                # dev server on :5173, proxies the API to the server
./build.sh                 # writes the built pages into release/client/
```

then commit the source and the built pages together, and redeploy the server.

> **TODO (production deploy):** the live server at `doodlebot.media.mit.edu`
> still gets its pages the old way: it downloads each page from `STATIC_HOST` (a
> GitHub Pages site) and caches it, and `/static/bust` clears that cache. When
> deploying the version that ships the pages in `release/client/`:
>
> - **before deploying**, compare the pages in `release/client/`
>   with what production serves today. The old default `STATIC_HOST` was
>   `https://mitmedialab.github.io/doodlebot-ai-live`, a different repo from
>   doodlebot-ai-live-client-suede, so the two builds may differ;
> - remove `STATIC_HOST` from the `environment:` of
>   `doodlebot.media.mit.edu/docker/compose.yml` (unused now, but misleading);
> - stop updating the front end by publishing to GitHub Pages and visiting
>   `/static/bust` (that route is gone). A front-end update is now
>   `client/build.sh` and a commit here, then a server redeploy.
>
> After deploying, open `/`, `/admin`, `/gallery`, `/robots` and `/viewer` on the
> live server and check each one loads. `/robots` and `/viewer` used to call
> `https://doodlebot.media.mit.edu/live` by hardcoded address and now call
> `./api/robots…` next to the page: check their robot lists load. Then delete
> this note.
