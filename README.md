# pv-inspect

Defect detection for photovoltaic inspection, as a service: a web page and an API that take **images, uploaded videos
and live streams** (a drone's video feed, an IP camera, a browser camera) and run the detectors trained in the
experiment repository (`yolo_ir`). That repository stays the place for trying models; this one is the product code.

```
browser ── web (nginx + React) ──/api,/ws──> backend (FastAPI + Ultralytics) <── rtsp ── mediamtx <── RTMP/RTSP/SRT ── drone
```

| Input | How | Endpoint |
|---|---|---|
| Image | upload | `POST /api/v1/images` (`?render=true` answers with the annotated JPEG) |
| Thermal + visible pair | upload both; the thermal one is aligned to the visible one first (`{"align":"off"}` for a registered pair). Without `ir`, only faults visible in the colour photo are looked for | `POST /api/v1/pairs` with files `rgb` and, optionally, `ir` (`?render=ir` or `rgb` answers with that picture annotated) |
| Video file, played live | upload, then watched like a stream at the video's own speed; totals at the end | `POST /api/v1/streams/file`, then as for watching a stream |
| Video file, annotated copy | upload, processed in the background | `POST /api/v1/videos`, then `GET /api/v1/videos/{id}` and `/annotated` |
| Live stream, pulled | the server opens an `rtsp://`, `rtmp://`, `srt://` or `http(s)://` URL | `POST /api/v1/streams {"kind":"pull","url":...}` |
| Live stream, pushed | a client sends JPEG frames over a WebSocket | `POST /api/v1/streams {"kind":"push"}`, then `/ws/streams/{id}/ingest` |
| Watching a stream | annotated MJPEG, detections as events | `GET /api/v1/streams/{id}/mjpeg`, `/ws/streams/{id}` |

Interactive API description: `http://localhost:8000/docs` on a running backend.

## Run it

```bash
cp .env.example .env                 # set MTX_PUBLISH_PASS, optionally PV_API_KEY
docker compose up --build            # web page: http://localhost:8080
```

The six DM-PV models (single-image IR and RGB, and the dual-branch pair models) are committed in `weights/`, about
41 MB; they are never baked into an image. The close-up photo model is not committed.
`scripts/sync_weights.sh ../yolo_ir` refreshes `weights/` from the experiment repository, close-up model included.

A drone that can only publish (DJI "RTMP live") sends to `rtmp://<host>:1935/drone1?user=<user>&pass=<pass>`; in the
web page's *Live stream* tab, watch it as `rtsp://mediamtx:8554/drone1`.

Development without containers:

```bash
cd backend && uv sync --extra inference && PV_WEIGHTS_DIR=../weights uv run uvicorn pvinspect.api:create_app --factory --port 8000
cd web && npm ci && npm run dev      # http://localhost:5173, proxies /api and /ws to :8000
```

## Tests

```bash
cd backend && uv sync && uv run pytest --cov        # fails under 80 % (pyproject.toml)
cd web && npm ci && npm run test:coverage           # fails under 80 % (vite.config.ts)
```

The backend tests need no weights and no model libraries: a stand-in model is injected, while decoding, video reading,
ffmpeg encoding, the HTTP API and the WebSockets are the real ones.

## Training your own weights

`training/` trains the detectors this service runs, on your own data: one YOLO per modality (thermal or visible), or a
dual-branch network that fuses both. It has its own environment (GPU PyTorch). Start with
[`training/README.md`](training/README.md); it also has the architecture diagrams.

```bash
cd training && uv sync && uv run python -m pvtrain check --dataset configs/dmpv.yaml
uv run python -m pvtrain train --dataset configs/dmpv.yaml --arch ir --device 0
uv run python -m pvtrain install --run runs/yolov8n_ir --weights-dir ../weights
```

## CI and images

`.github/workflows/ci.yml` lints, tests with the coverage floor, and builds both images on every push and pull
request. On pushes to `main` and `v*` tags it also pushes them to Docker Hub, once these exist in the GitHub
repository settings:

- variable `DOCKERHUB_REPOSITORY` (`namespace/name`), secrets `DOCKERHUB_USERNAME` and `DOCKERHUB_TOKEN`.

The backend image is about 2.8 GB (CPU PyTorch, Ultralytics, OpenCV, ffmpeg); the web image is about 90 MB.
Both images go to that **one** repository, told apart by tag (`backend-latest`, `web-latest`, `backend-<sha>`, ...),
because a free Docker Hub account has a single private repository. Before pushing, `scripts/dockerhub_private.py`
checks that the repository is private and stops the job if it is public; create the repository as private by hand
first to be sure.

## Settings (backend, `PV_*` environment variables)

`PV_WEIGHTS_DIR`, `PV_DEVICE` (`auto`, `cpu`, `cuda`, `mps`), `PV_API_KEY`, `PV_MAX_IMAGE_BYTES`, `PV_MAX_VIDEO_BYTES`,
`PV_MAX_STREAMS`, `PV_STREAM_SCHEMES`, `PV_STREAM_ALLOWED_HOSTS`, `PV_STREAM_ALLOW_PRIVATE`, `PV_STREAM_MAX_FPS`,
`PV_VIDEO_MAX_FPS` (detections per second of a video played live, 25), `PV_MAX_PLAY_SECONDS` (such a video is ended
after this long, 1800); the full list with defaults is `backend/src/pvinspect/config.py`.

Security notes: uploads are checked by file signature before a decoder sees them; stream URLs are limited to the
listed schemes, never link-local addresses, and FFmpeg may not open local files for them; set
`PV_STREAM_ALLOWED_HOSTS` to restrict pulls to named hosts. Without `PV_API_KEY` the API is open to whoever can reach
it.

## Not here yet

Pairs are still images only (no video or stream). A thermal image computed from the visible one (a recoloured photo)
is refused: it holds no temperatures, and the models report bright paint as hotspots. The check catches recolouring,
not every trick, and also refuses camera images with visible edges mixed in (MSX). Alignment works from the pictures' edges and an affine model, with
no camera calibration: lens distortion is not corrected, the thermal view must cover at least a third of the visible
one's width near its centre, and it has been measured on DM-PV only (see `backend/src/pvinspect/alignment.py`).
The review-and-relabel tool and the whole-photo panel classifier of the `yolo_ir` Gradio app are not ported. The
image is CPU-only.
