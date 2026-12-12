# VidFuse-V3

Multimodal (visual + audio + text) video summarization platform. Final-year B.Tech CSE project. Built with free, open-source tools only. See [ENV-CONTRACT.md](ENV-CONTRACT.md) for the binding engineering rules.

## Current status

**Phase 5 (media processing):** uploads are processed automatically: metadata, sampled frames and scene boundaries. There is no transcript, summary or highlight video yet, and no ML. Verified on Linux; not yet verified on Windows.

| Area | Status |
|---|---|
| Project skeleton, contract, dependency files, `.env.example` | Implemented (Phase 0) |
| Backend foundation: FastAPI app, settings, SQLite + SQLAlchemy, Alembic, health endpoint, tests | Implemented (Phase 1) |
| Database tables for videos and jobs | Implemented (Phase 4) |
| Database table for summaries | Planned (Phase 8) |
| Authentication: register, login (JWT access token), current user, Argon2id hashing, `users` table | Implemented (Phase 2) |
| Refresh tokens, logout, login rate limiting, password reset, email verification | Planned (not in Phase 2) |
| Frontend: dashboard, login, register, profile | Implemented (Phase 3) |
| Video upload, job status, history, retry (API and dashboard) | Implemented (Phase 4) |
| Background worker (separate process, started by the API) | Implemented (Phase 5) |
| Media processing: probing, frame sampling, scene detection | Implemented (Phase 5) |
| Audio extraction and speech-to-text (transcript) | Planned |
| Feature extractors and cache | Planned (Phase 6) |
| Dataset loaders, training, evaluation | Planned (Phase 7) |
| Inference, selection, rendering, results page | Planned (Phase 8) |
| YouTube metadata, history, profile | Planned (Phase 9) |
| Hardening, benchmarks, final docs | Planned (Phase 10) |

No model has been trained. No metrics or performance figures exist yet.

## Prerequisites (all free)

- Python **3.12**
- Node.js **>= 22.22.2** (22 LTS line)
- PostgreSQL: **not needed now** (Phase 1 uses SQLite). Possible later.
- FFmpeg and ffprobe **6.0 or newer** on PATH (Windows: `winget install --id Gyan.FFmpeg -e`, then open a new terminal)
- Git

## Setup (Windows PowerShell)

Run from the repository root.

```powershell
# Python environment (one venv for backend and ML)
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1          # if blocked: Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
python -m pip install --upgrade pip
pip install -r requirements.txt       # backend
# Media processing (needed by the worker, without the large ML packages)
pip install -c requirements-ml.txt numpy opencv-python-headless scenedetect-headless
# pip install -r requirements-ml.txt  # everything for later ML phases (large download)

# Configuration
Copy-Item .env.example .env           # then edit .env

# Frontend dependencies
cd frontend
npm ci
cd ..
```

`requirements-ml.txt` installs the CPU build of PyTorch on Windows. For an NVIDIA GPU, follow the selector on pytorch.org to install a CUDA build of `torch`/`torchvision` instead (this has not been tested here).

## Run the backend (Phase 1)

All backend commands run from the `backend` folder with the venv active. After pulling new code, run `alembic upgrade head` again.

```powershell
.\.venv\Scripts\Activate.ps1
Copy-Item .env.example .env          # first time only; if .env already exists see the note below
cd backend

# Create/upgrade the local SQLite database (creates data\vidfuse.sqlite and the users table)
alembic upgrade head

# Start the API with auto-reload
uvicorn app.main:app --reload
```

- Root: http://127.0.0.1:8000/
- Health: http://127.0.0.1:8000/api/v1/health returns `{"status":"ok","version":...,"database":"ok"}`, or HTTP 503 with `"database":"unavailable"` if the database cannot answer a query.
- Interactive API docs: http://127.0.0.1:8000/docs

**Set `JWT_SECRET_KEY` before starting the server (required since Phase 2).** The server refuses to start without it. Generate one and paste it into `.env` after `JWT_SECRET_KEY=`:

```powershell
python -c "import secrets; print(secrets.token_urlsafe(64))"
```

**If your `.env` was copied from the Phase 0 `.env.example`**, change its `DATABASE_URL` line to `DATABASE_URL=sqlite:///./data/vidfuse.sqlite`. The old PostgreSQL value makes the health endpoint report the database as unavailable (no PostgreSQL server is required or used in Phase 1).

Useful Alembic commands (from `backend`): `alembic current`, `alembic history`, `alembic heads`, `alembic upgrade head`, `alembic downgrade -1` (undo the latest migration), `alembic downgrade base`, `alembic check`, and `alembic revision --autogenerate -m "message"` after changing a model (always review the generated file).

Migrations so far: `c9c5116d8dc3` (empty baseline, Phase 1), `dded09bcbc2f` (creates `users`, Phase 2), `a6e96ff8d706` (creates `videos` and `jobs`, Phase 4).

## Authentication API (Phase 2)

All endpoints are under `/api/v1/auth`. Interactive docs: http://127.0.0.1:8000/docs (use **Authorize** and paste the token).

| Method and path | Purpose | Success | Errors |
|---|---|---|---|
| `POST /register` | Create an account. Body: `name`, `email`, `password` | `201` safe profile | `409` email already registered, `422` invalid input |
| `POST /login` | Body: `email`, `password` | `200` `{"access_token", "token_type":"bearer", "expires_in"}` | `401` wrong email or password (same message for both), `403` account disabled, `422` malformed body |
| `GET /me` | Profile of the token's owner. Header `Authorization: Bearer <token>` | `200` safe profile | `401` missing, malformed, expired or invalid token, `403` account disabled |

Rules:

- **Email** is trimmed and lower-cased before it is validated, stored or compared, so `Alice@Example.com` and `alice@example.com` are the same account. No DNS lookup is done.
- **Password**: 8 to 128 characters with at least one letter and one number. It is hashed with Argon2id and only the hash is stored. API responses never include the hash, and rejected passwords are never echoed back in error bodies.
- **Name**: 1 to 100 characters.
- The access token is a JWT signed with `JWT_ALGORITHM`. Signature, expiry and the algorithm are verified on every request. There is no refresh token yet: when the token expires, log in again.

Example (Windows PowerShell, server running on port 8000):

```powershell
$base = "http://127.0.0.1:8000/api/v1"

$register = @{ name = "Alice"; email = "alice@example.com"; password = "Sup3rSecret99" } | ConvertTo-Json
Invoke-RestMethod -Method Post -Uri "$base/auth/register" -ContentType "application/json" -Body $register

$login = @{ email = "alice@example.com"; password = "Sup3rSecret99" } | ConvertTo-Json
$token = (Invoke-RestMethod -Method Post -Uri "$base/auth/login" -ContentType "application/json" -Body $login).access_token

Invoke-RestMethod -Uri "$base/auth/me" -Headers @{ Authorization = "Bearer $token" }
```

Equivalent with curl: `curl -X POST http://127.0.0.1:8000/api/v1/auth/login -H "Content-Type: application/json" -d "{\"email\":\"alice@example.com\",\"password\":\"Sup3rSecret99\"}"`, then send the token as `-H "Authorization: Bearer <token>"`.

Known limits (see Planned items above): no login rate limiting yet, so repeated password guessing is not throttled. The duplicate-email error (`409`) reveals that an email is registered. These are accepted for now and to be revisited in the hardening phase.

## Media processing (Phase 5)

Starting the API also starts one **worker** as a separate process. It takes queued jobs one at a time, so uploads need no manual step. If the worker cannot start (FFmpeg or a media library is missing, or the database is not migrated), the reason is printed in the backend terminal and the dashboard says that videos are waiting.

To run it yourself instead, set `WORKER_AUTOSTART=false` and run `python -m app.worker` from `backend`. Several workers are safe: each job is claimed atomically.

For each video:

1. **Probe** (ffprobe): resolution, rotation, FPS, codecs. Resolution and duration limits are checked again.
2. **Frames** (ffmpeg): one full decode, saving the first frame of every interval as a JPEG and counting all frames. A file that decodes clearly short of its declared length fails.
3. **Scenes** (PySceneDetect `ContentDetector`): start and end of each scene.

Output goes to `DATA_DIR/processed/<video id>/run-<id>/`: `frames/`, `frames.json`, `scenes.json`, `metadata.json` (which records tool versions and settings). Measured values are also in the `video_media` table.

| Situation | What happens |
|---|---|
| Damaged or unsupported video, limit exceeded | `failed` with a reason; **Retry** queues it again |
| Unexpected error (disk full, ...) | Queued again, `failed` after `JOB_MAX_ATTEMPTS` |
| Server stopped with Ctrl+C or reloaded | Job returns to `queued` without using an attempt |
| Worker killed or computer switched off | Recovered after `JOB_STALE_AFTER_SECONDS` |

Originals in `DATA_DIR/uploads/` and job history are never deleted by processing.

## Upload and job API (Phase 4)

All endpoints need `Authorization: Bearer <token>` and only ever return the caller's own data.

| Method and path | Purpose | Success | Errors |
|---|---|---|---|
| `GET /api/v1/videos/limits` | Current size, duration and format limits | `200` | `401` |
| `POST /api/v1/videos` | Upload one video and queue a job | `201` job with its video | `401`, `413` too large, `422` rejected file |
| `GET /api/v1/jobs?limit=20&offset=0` | Upload history, newest first (`limit` 1 to 100) | `200` `{items, total}` | `401` |
| `GET /api/v1/jobs/{id}` | Status of one job | `200` | `401`, `404` |
| `GET /api/v1/jobs/{id}/media` | Metadata, sampled frame times and scenes (Phase 5) | `200` | `401`, `404`, `409` not processed |
| `POST /api/v1/jobs/{id}/retry` | Queue a failed job again | `200` | `401`, `404`, `409` not failed or file missing |

**Upload format.** The request body is the file itself, **not** a multipart form, so the server can check the token before reading it and enforce the size limit while streaming. Headers: `Content-Type` (the video's MIME type) and `X-Filename` (the original name, percent-encoded).

```powershell
Invoke-RestMethod -Method Post -Uri "$base/videos" -InFile ".\clip.mp4" -ContentType "video/mp4" `
  -Headers @{ Authorization = "Bearer $token"; "X-Filename" = [uri]::EscapeDataString("clip.mp4") }
```

**Accepted files:** `.mp4` (`video/mp4`), `.mov` (`video/quicktime`), `.webm` (`video/webm`), `.mkv` (`video/x-matroska` or `video/matroska`). The server checks extension, MIME type, file signature, size and duration.

**Storage:** `DATA_DIR/uploads/<user id>/<random id>.<ext>`. The database holds metadata only; file names from the user are never used as paths.

**Job states:** `queued`, `processing`, `completed`, `failed`. `completed` currently means media processing finished, not that a summary exists. The job list also returns `worker_running`.

**Limits of the upload checks:** only container headers are read. Duration is what the file declares, and a file with a valid header but unplayable content is accepted. Processing then measures and decodes the video. Files whose header has no duration are rejected, which includes fragmented MP4 and some browser or screen recordings; re-exporting them usually fixes this.

## Run the tests

```powershell
cd backend
pytest
```

Tests use `TEST_DATABASE_URL` (SQLite) and temporary databases; they never touch the development database or your real `JWT_SECRET_KEY` (each run generates a random test secret).

## Environment variables

All variables are defined in `.env.example` (copy it to `.env`). **Only those marked "Phase 1" to "Phase 5" are read by code today.** A blank value means "use the default". The rest are defined for later phases and ignored until then. A relative SQLite path is resolved from the repository root, so the commands work from any folder.

| Variable | Purpose | Used from |
|---|---|---|
| `APP_ENV` | `development`, `test` or `production` (default `development`) | Phase 1 |
| `CORS_ORIGINS` | Allowed browser origins, comma-separated; `*` is rejected (default `http://localhost:5173`) | Phase 1 |
| `DATABASE_URL` | SQLAlchemy URL (default `sqlite:///./data/vidfuse.sqlite`; PostgreSQL later) | Phase 1 |
| `TEST_DATABASE_URL` | SQLite database for tests; must be SQLite (default `sqlite:///./data/test.sqlite`) | Phase 1 |
| `DATA_DIR` | Root for uploads, features, checkpoints, outputs (default `./data`, relative to the repository root) | Phase 4 |
| `MAX_VIDEO_DURATION_SECONDS`, `MAX_VIDEO_SIZE_MB` | Upload limits (900 s, 500 MB) | Phase 4 |
| `JWT_SECRET_KEY` | **Required.** Token signing secret, at least 32 characters; the server will not start without it | Phase 2 |
| `JWT_ALGORITHM` | `HS256` (default), `HS384` or `HS512` | Phase 2 |
| `ACCESS_TOKEN_EXPIRE_MINUTES` | Access-token lifetime, 1 to 1440 (default 15) | Phase 2 |
| `REFRESH_TOKEN_EXPIRE_DAYS` | Defined, **not read yet** (no refresh tokens) | later |
| `JOB_STALE_AFTER_SECONDS`, `JOB_MAX_ATTEMPTS` | When a silent job is recovered, and how often it is tried (defaults 300 and 3) | Phase 4 |
| `WORKER_POLL_INTERVAL_SECONDS` | How often an idle worker looks for jobs (default 2) | Phase 5 |
| `WORKER_AUTOSTART` | Start the worker with the API (default `true`) | Phase 5 |
| `MEDIA_COMMAND_TIMEOUT_SECONDS` | Time limit for each processing step (default 900) | Phase 5 |
| `MAX_VIDEO_PIXELS` | Largest accepted width x height (default 8847360, 4096x2160) | Phase 5 |
| `FRAME_SAMPLE_INTERVAL_SECONDS` | One frame is kept per interval (default 1.0) | Phase 5 |
| `FRAME_MAX_WIDTH` | Saved frames are scaled down to this width (default 640) | Phase 5 |
| `SCENE_DETECTION_THRESHOLD` | Lower finds more cuts (default 27.0) | Phase 5 |
| `SCENE_MIN_LENGTH_SECONDS` | Shortest scene (default 0.6) | Phase 5 |
| `FFMPEG_PATH` | Optional path to ffmpeg or its folder; ffprobe must be beside it | Phase 5 |
| `ML_DEVICE`, `WHISPER_MODEL_SIZE` | Device and ASR model size | Phases 5-8 |
| `YOUTUBE_API_KEY` | Optional free key, metadata only | Phase 9 |
| `VITE_API_BASE_URL` | Backend URL seen by the frontend; empty uses the dev proxy (see `frontend/PHASE3.md`) | Phase 3 |

## Repository layout

```
ENV-CONTRACT.md  README.md  .gitignore  .env.example
requirements.txt        backend dependencies (pinned)
requirements-ml.txt     ML / media dependencies (pinned)
frontend/               React + TypeScript + Vite app
backend/
  app/main.py           FastAPI app, CORS, root endpoint
  app/api/health.py     GET /api/v1/health
  app/api/auth.py       register, login, me
  app/api/deps.py       get_current_user dependency (Bearer token)
  app/api/videos.py     upload and limits
  app/worker.py         job worker process
  app/media/            ffmpeg.py, scenes.py, pipeline.py (no database code)
  app/api/jobs.py       history, status, retry
  app/services/         video_service.py, video_validation.py, job_service.py
  app/models/           video.py, job.py
  app/core/security.py  Argon2id hashing, JWT create/verify
  app/services/         auth_service.py: registration and login logic
  app/schemas/auth.py   request/response models
  app/models/user.py    User table
  app/core/config.py    validated settings (the only module that reads configuration)
  app/db/               SQLAlchemy Base, engine, session dependency
  alembic/, alembic.ini migrations
  tests/                pytest suite
  pytest.ini
ml/                     training and feature code (not created yet)
data/                   git-ignored local datasets, features, checkpoints, uploads, outputs
```

## Licences

Checked on 2026-12-11 from package registry metadata (PyPI, npm) and the Google Fonts repository. This is metadata-level verification, not legal advice.

| Item | Licence | Status |
|---|---|---|
| fastapi, pydantic, pydantic-settings, SQLAlchemy, alembic, pytest, faster-whisper, open_clip_torch (code), argon2-cffi, PyJWT | MIT | Verified (registry) |
| email-validator | Unlicense (public domain) | Verified (registry) |
| uvicorn, httpx, scenedetect, h5py, numpy, scipy | BSD-style | Verified (registry) |
| torch, torchvision, sentence-transformers, opencv-python-headless | Apache-2.0 / BSD | Verified (registry) |
| librosa | ISC | Verified (registry) |
| psycopg | LGPL-3.0 | Verified (registry). Free to use as an unmodified library dependency. |
| React, Vite, Tailwind CSS, Vitest, Testing Library | MIT | Verified (npm) |
| TypeScript | Apache-2.0 | Verified (npm) |
| Manrope, DM Serif Display (fonts) | SIL OFL 1.1 | Verified (Google Fonts repository). Free to use and embed; keep the licence text with any bundled font files. |
| OpenCLIP ViT-B/32 **pretrained weights** | Depends on the specific weights | **Unverified.** Must be checked before download (Phase 6). |
| Whisper model weights (via faster-whisper) | Not checked | **Unverified.** Check before download (Phase 5). |
| all-MiniLM-L6-v2 | Not checked | **Unverified.** Check before download (Phase 6). |
| TVSum, SumMe datasets | Not checked | **Unverified.** Exact terms must be read before download (Phase 7). |

Added in Phase 5 (licences from installed package metadata, checked 2026-12-12):

| Item | Licence | Note |
|---|---|---|
| scenedetect-headless 0.7.4 | BSD-3-Clause | Official headless build of PySceneDetect |
| opencv-python-headless 5.1.0.95 | Apache-2.0 | Wheels bundle third-party binaries, including FFmpeg (LGPL); see `cv2/LICENSE-3RD-PARTY.txt` |
| numpy 2.5.5 | BSD-3-Clause and other permissive licences | |
| click, colorama (dependencies) | BSD | |
| platformdirs (dependency) | MIT | |
| tqdm (dependency) | MPL-2.0 and MIT | |
| FFmpeg program (installed separately, not part of this repository) | LGPL or GPL, depending on the build. The gyan.dev builds are GPLv3 | Run as a separate program. Check the terms before redistributing it |

## Product requirements for later phases

The finished product must provide the following. **None is implemented yet.**

- A transcript, a generated text summary and a playable highlight video.
- Playback of the original upload beside the results. Plan: an owner-checked streaming endpoint with HTTP Range support and short-lived playback links (a `<video>` element cannot send the `Authorization` header). MKV and some codecs do not play in browsers, so a browser-friendly copy may be needed; the original stays.
- **User-controlled deletion** of a video. Originals are kept until then. Plan: `DELETE /api/v1/videos/{id}`, returning 404 for other users' videos; delete the video, job, media and summary rows in one transaction (a running worker then loses its claim and discards its output); then remove the upload and `processed/<video id>/`, recording any file that could not be removed so it can be retried. The dashboard asks for confirmation.

## Datasets and models

None downloaded. Sources, versions, licences and checksums will be recorded here when first used.

## Known limits

- The project targets local development. No deployment configuration exists, by design.
- YouTube support will be metadata plus user-uploaded video only.
- Initial limits: 15 minutes and 500 MB per video (configurable).
- There is no per-user storage quota, upload rate limit or way to delete an upload yet.
- Sampled frames add to disk use: up to 900 images for a 15-minute video at the default interval.
- One video is processed at a time. Processing speed has not been benchmarked.
- A video whose damaged parts FFmpeg can conceal may still be processed.
- If the server is killed during an upload, a `.part` file can remain under `DATA_DIR/uploads/`; it is safe to delete.
- Hardware performance: **not yet benchmarked.**
- SQLite is for early local development only. Behaviour on PostgreSQL has not been tested.
