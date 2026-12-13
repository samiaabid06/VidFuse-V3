# VidFuse-V3

Multimodal (visual + audio + text) video summarization platform. Final-year B.Tech CSE project. Built with free, open-source tools only. See [ENV-CONTRACT.md](ENV-CONTRACT.md) for the binding engineering rules.

## Current status

Labels follow ENV-CONTRACT.md: **Implemented** (done and verified as described), **Partially implemented**, **Planned**.

Upload, processing, the AI analysis pipeline, playback, deletion and the results page all exist. **No model has been trained, no real dataset has been downloaded and no metric has been measured.** Real pretrained model weights (Whisper, OpenCLIP, MiniLM) could not be downloaded in the environment where this code was written, so the pipeline's real-model path has **not** been run end to end; see 'Verification record'.

| Area | Status |
|---|---|
| Project skeleton, contract, dependency files, `.env.example` | Implemented |
| Backend foundation: FastAPI, settings, SQLite + SQLAlchemy, Alembic, health endpoint | Implemented |
| Authentication: register, login (JWT), current user, Argon2id | Implemented |
| Refresh tokens, logout, login rate limiting, password reset, email verification | Planned |
| Frontend: dashboard, login, register, profile | Implemented |
| Upload, job status, history, retry (media and AI analysis) | Implemented |
| Background worker (separate process, started by the API) | Implemented |
| Media processing: probing, frame sampling, scene detection | Implemented |
| Owner-only video playback and downloads with HTTP Range (seeking) | Implemented (tested with real HTTP requests and in the test suite; browser playback not tested here) |
| Video deletion with confirmation, including files; cleanup of failed or deleted work | Implemented |
| AI analysis pipeline: audio extraction, transcript, visual/audio/text features, scoring, moments, extractive summary, keyframes, highlight MP4 | Partially implemented: every stage is tested, but speech recognition and sentence embeddings were tested with stand-ins, and OpenCLIP with random weights, because the real weights could not be downloaded where this was developed |
| Results page: summary, moments, transcript, keyframes, highlight player, downloads | Implemented (component tests; not yet viewed with a real analysed video in a browser) |
| Temporal fusion model (PyTorch), checkpoints, `train`, `evaluate`, `infer`, dataset preparation | Partially implemented: complete and tested on synthetic data only. No dataset downloaded, no training run, no result |
| Trained model in the application | Planned: needs a trained checkpoint. Until then moments are ranked by an unsupervised heuristic and every result says so |
| Abstractive (newly written) summaries | Planned. The summary is extractive: real sentences from the transcript |
| YouTube metadata, profile history | Planned |
| Hardening, benchmarks, deployment | Planned |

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
# Media processing only (no AI analysis): small download
# pip install -c requirements-ml.txt numpy opencv-python-headless scenedetect-headless
# Media processing AND AI analysis, training and evaluation (large download, several GB with PyTorch):
pip install -r requirements-ml.txt

# Configuration
Copy-Item .env.example .env           # then edit .env

# Frontend dependencies
cd frontend
npm ci
cd ..
```

`requirements-ml.txt` installs the CPU build of PyTorch on Windows (not yet verified on Windows). For an NVIDIA GPU, follow the selector on pytorch.org to install a CUDA build of `torch`/`torchvision` instead (this has not been tested here).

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

Migrations so far: `c9c5116d8dc3` (empty baseline, Phase 1), `dded09bcbc2f` (creates `users`, Phase 2), `a6e96ff8d706` (creates `videos` and `jobs`), `e6121ae72a9a` (creates `video_media`), `b7d41c2f9a10` (creates `video_analysis`).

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

**Job states:** `queued`, `processing`, `completed`, `failed`. `completed` means media processing finished, **not** that the AI analysis has; the analysis has its own status (see 'Video, analysis and download API'). The job list also returns `worker_running`.

**Limits of the upload checks:** only container headers are read. Duration is what the file declares, and a file with a valid header but unplayable content is accepted. Processing then measures and decodes the video. Files whose header has no duration are rejected, which includes fragmented MP4 and some browser or screen recordings; re-exporting them usually fixes this.

## Video, analysis and download API

All endpoints need `Authorization: Bearer <token>` and only ever act on the caller's own data; another user's video gives `404`, never `403`. File endpoints (`stream`, `highlight`, `keyframes`, `download`) also accept a **short-lived link token** as `?token=...`, because a `<video>` element cannot send headers. Get one from `POST /videos/{video_id}/access-token`. A link token is valid for one video only, expires after `ASSET_TOKEN_EXPIRE_MINUTES`, and cannot be used to log in. Like any token in a URL it can appear in server logs and browser history, which is why it is short-lived and scoped.

| Method and path | Purpose | Errors |
|---|---|---|
| `POST /api/v1/videos/{video_id}/access-token` | `{token, expires_in}` for the file URLs below | `401`, `404` |
| `GET /api/v1/videos/{video_id}/stream` | The original upload. Supports `Range: bytes=a-b`, `bytes=a-`, `bytes=-n` (`206 Partial Content`); invalid ranges give `416`; several ranges at once are not supported and the whole file is sent | `401`, `404` |
| `GET /api/v1/videos/{video_id}/highlight` | The highlight MP4 (Range supported) | `401`, `404` |
| `GET /api/v1/videos/{video_id}/keyframes/{n}` | JPEG keyframe of important moment `n` | `401`, `404` |
| `GET /api/v1/videos/{video_id}/download/{kind}` | `kind` = `original`, `transcript` (.txt), `summary` (.txt) or `highlight` (.mp4), sent as an attachment | `401`, `404`, `422` |
| `DELETE /api/v1/videos/{video_id}` | Deletes the video, its job, analysis and every stored file. `204` | `401`, `404` |
| `GET /api/v1/jobs/{job_id}/analysis` | Status, scoring method and note, summary, important moments with reasons, warnings | `401`, `404`, `409` not processed yet |
| `GET /api/v1/jobs/{job_id}/analysis/transcript` | Transcript segments with timestamps | `401`, `404`, `409` analysis not finished |
| `POST /api/v1/jobs/{job_id}/analysis/retry` | Queue a failed analysis again | `401`, `404`, `409` not failed |
| `GET /api/v1/analysis/capabilities` | Whether AI analysis can run here: libraries installed, missing libraries, trained checkpoint present | `401` |

Each job in `GET /api/v1/jobs` and `GET /api/v1/jobs/{id}` has an `analysis` object (`status`, `stage`, `error_message`, `finished_at`; `null` until media processing has finished). **The two statuses are separate**: a job with `status: "completed"` has finished media processing only. The AI analysis has its own `queued`, `processing`, `completed` or `failed`.

**Deletion.** The database rows are removed in one transaction, then the original, the extracted frames and all outputs. A worker that is still busy with the video loses its claim, saves nothing and removes its own output. A file that cannot be removed right away (for example one another program holds open on Windows) is written to `DATA_DIR/pending-deletions.txt` and retried by the worker while it is idle. Paths are always built by the server and checked to lie inside `DATA_DIR`.

## AI analysis

After media processing completes, an analysis is queued in the same transaction. The worker picks it up (media jobs first) and runs these stages. The dashboard and results page show the current stage by name; there is no percentage, because the stages have no honest progress measure.

| Stage | What happens | Tool |
|---|---|---|
| `loading` | Choose CPU or GPU (`ML_DEVICE`) | PyTorch |
| `visual` | Embed the frames already saved by media processing (no frame is decoded twice) | OpenCLIP (`CLIP_MODEL_NAME`, `CLIP_PRETRAINED`) |
| `audio` | Decode the audio track to 16 kHz mono WAV; per-second loudness (dB), onset strength, spectral centroid, zero-crossing rate, spectral flatness | FFmpeg, librosa |
| `transcribe` | Speech to text with timestamps. Segments Whisper itself rates as probably not speech are dropped | faster-whisper (`WHISPER_MODEL_SIZE`) |
| `text` | Embed each transcript segment; align to the time grid by overlap | sentence-transformers (`TEXT_MODEL_NAME`) |
| `scoring` | Importance of every time bin (see below) | trained checkpoint or heuristic |
| `selection` | Cut the video into segments (scenes, split at `SEGMENT_MAX_SECONDS`), then choose segments by 0/1 knapsack so that the total length is at most `SUMMARY_BUDGET_RATIO` of the video (at least `HIGHLIGHT_MIN_SECONDS`); adjacent chosen segments are merged into one moment | NumPy |
| `summary` | Extractive: pick up to `SUMMARY_MAX_SENTENCES` real transcript sentences (relevance to the transcript's centre, penalising repetition); a transcript of 40 words or fewer is shown in full | sentence embeddings |
| `highlight` | Cut the chosen moments and join them into an H.264/AAC MP4; copy a keyframe (one of the frames already saved) for each moment | FFmpeg |
| `saving` | Transcript, summary and score files; database record | |

**One time grid.** Bin *i* covers seconds [*i*·step, (*i*+1)·step), with step = `FRAME_SAMPLE_INTERVAL_SECONDS` (default 1 s). Visual frames, audio features and transcript text are all placed on this grid, and each modality has an explicit mask. A bin without speech has a masked text feature; a video without audio has a masked audio feature. Missing data is never filled with made-up numbers.

**Scoring.**

- *Trained model* (`scoring_method: "model"`): used when a checkpoint exists at `CHECKPOINT_PATH` (default `DATA_DIR/checkpoints/vidfuse.pt`) and was trained with exactly the same extractor settings and library versions; otherwise the analysis fails with a message saying so (ENV-CONTRACT.md, section H). The model projects the three modalities to a common size (a learned "missing" vector replaces masked ones), merges them and runs a Transformer encoder over the whole video, so a moment's score depends on its context. The reasons shown for each moment come from masking one modality at a time and measuring how far the score falls.
- *Unsupervised heuristic* (`scoring_method: "heuristic"`): used when there is no checkpoint. It is **not a trained model**, and the results page says so. It mixes up to six signals computed from the real features, each scaled to 0..1 per video, using only the signals whose modality is present: typicality of the frame (0.25), visual change (0.15), audio loudness (0.20), audio onsets (0.10), speech activity (0.10), closeness of the speech to the transcript's main topics (0.20); then a 3-bin moving average. A signal that is constant across the whole video is left out. The reasons shown for a moment are these signals' shares.

**What each outcome looks like**

| Situation | Result |
|---|---|
| Video has no audio track | `transcript_status: no_audio`; no summary text (a note says why); moments and highlight use visual signals |
| Audio but no speech | `no_speech`; same as above with audio signals |
| Speech model fails | `failed`, a warning is shown, the rest of the analysis completes |
| Visual or text model cannot be loaded (for example no internet on the first run) | Analysis `failed` with an actionable message; **Retry analysis** queues it again |
| Checkpoint trained with different extractors | Analysis `failed`, naming what differs |
| Unexpected error (disk full, ...) | Queued again, `failed` after `JOB_MAX_ATTEMPTS` |
| Video deleted or worker stopped meanwhile | Nothing is saved; a stopped worker queues the analysis again without using an attempt |

Outputs are stored in `DATA_DIR/processed/<video id>/run-<id>/analysis/`: `transcript.json`, `transcript.txt`, `summary.txt`, `scores.json` (per-bin scores and components), `features.npz`, `keyframes/NN.jpg`, `highlight.mp4`. Every analysis records the extractor signature, device, scoring note and (for a checkpoint) its training configuration and evaluation in the `video_analysis` table.

**Limitations of the summary.** It is extractive: it selects real sentences and does not paraphrase. A video without speech gets no text summary rather than an invented one. Highlights are chosen at scene/segment level, not by understanding the story.

**Model downloads.** The first analysis downloads three models from the Hugging Face hub and caches them (default `%USERPROFILE%\.cache\huggingface`; change with `HF_HOME`). Internet access is needed once; afterwards analysis runs offline. Nothing is paid or requires an account.

| Model | Source | Licence |
|---|---|---|
| OpenCLIP ViT-B-32, tag `laion2b_s34b_b79k` | `laion/CLIP-ViT-B-32-laion2B-s34B-b79K` | **Unverified.** The model card must be read before the first download |
| faster-whisper `tiny`/`base`/`small` | downloaded by faster-whisper from the Hub (CTranslate2 conversions of OpenAI Whisper) | **Unverified.** Check the model card |
| `sentence-transformers/all-MiniLM-L6-v2` | Hugging Face hub | **Unverified.** Check the model card |

The licences could not be checked from the environment this was written in (the Hub was unreachable). Record the exact revisions and checksums here after your first download (ENV-CONTRACT.md, section E).

**GPU.** Optional. `ML_DEVICE=auto` uses CUDA if PyTorch can see a GPU. The default `pip` PyTorch on Windows is CPU-only; for an NVIDIA GPU install a CUDA build of `torch` and `torchvision` from pytorch.org first (not tested here). `ML_DEVICE=cuda` without a GPU is an error, not a silent fallback.

**Speed.** Not benchmarked. Speech recognition on CPU is the slowest stage.

## Datasets, training and evaluation

Training is offline and never starts when a video is uploaded. **No dataset is bundled or downloaded by this code, and nothing has been trained.** Everything below is implemented and tested on small synthetic annotation files only; the real file formats are as documented by the dataset authors and have **not** been checked against the real files.

| | TVSum | SumMe |
|---|---|---|
| What | 50 YouTube videos, importance scores from 20 annotators | 25 videos, per-frame selections from about 15 annotators |
| Official source | https://github.com/yalesong/tvsum (the dataset has been distributed from http://people.csail.mit.edu/yalesong/tvsum; the earlier Yahoo Webscope download is gone) | https://gyglim.github.io/me/vsum/index.html |
| Licence / terms | The repository README says the videos are CC-BY 3.0. The annotations' own terms were not separately verified. Read the page before use | **Not verified.** Read the terms on the official page before downloading |
| Expected layout | `ydata-tvsum50-anno.tsv` and `video/<video id>.mp4` | `GT/<name>.mat` (with `user_score`, frames x users) and `videos/<name>.mp4` |

Download the files yourself into `data\datasets\tvsum` or `data\datasets\summe` (git-ignored). Do not redistribute them. Containers other than `.mp4/.mov/.webm/.mkv` (for example `.avi`) are skipped by the preparation script: convert them with FFmpeg first.

Run from the `backend` folder with the venv active:

```powershell
# 1. Extract features and labels with the SAME extractors the application uses (slow: it runs speech recognition)
python -m app.ml.prepare_dataset --dataset tvsum --root ..\data\datasets\tvsum --output-dir ..\data\features\tvsum
#    --no-speech skips transcription (the text modality stays masked)

# 2. Train (CPU is fine; a GPU is used when ML_DEVICE allows it). All options: python -m app.ml.train --help
python -m app.ml.train --dataset tvsum --features-dir ..\data\features\tvsum --output-dir ..\data\runs\tvsum-fold0 --fold 0 --seed 12345
#    or put any options in a JSON file:  --config run.json

# 3. Evaluate a checkpoint on a fold's held-out test videos, next to two baselines
python -m app.ml.evaluate --checkpoint ..\data\runs\tvsum-fold0\vidfuse.pt --features-dir ..\data\features\tvsum --dataset tvsum --split-file ..\data\runs\tvsum-fold0\splits.json --fold 0 --output ..\data\runs\tvsum-fold0\eval.json

# 4. Use it in the application (restart the worker afterwards)
New-Item -ItemType Directory -Force ..\data\checkpoints | Out-Null
Copy-Item ..\data\runs\tvsum-fold0\vidfuse.pt ..\data\checkpoints\vidfuse.pt

# Summarise one video file without the web app (uses the checkpoint if it exists)
python -m app.ml.infer path\to\video.mp4 --output-dir ..\data\demo
```

**What training does.** Videos are split **by video** into train, validation and test (5-fold by default; fold *k* is the test set, the next fold the validation set, the rest training), seeded and saved in `splits.json`. The model (`TemporalFusionModel`) is trained with a binary cross-entropy loss against the per-bin importance (TVSum: mean of annotators; SumMe: share of annotators who selected the bin), with random hiding of audio or text during training so it also works when they are missing. Audio normalisation statistics come from training videos only. The epoch with the best **validation** F-score is kept; the test videos are scored once, at the end. The run folder holds `vidfuse.pt`, `splits.json` and `results.json`. The checkpoint stores weights, model configuration, normalisation statistics, extractor signature, split, training configuration (including the seed), code commit (if Git is available) and the evaluation results. It is loaded with `weights_only=True`, so a checkpoint file cannot run code. Features from different extractor settings than the current ones are refused.

**Evaluation protocol** (`app/ml/evaluate.py`). The video is cut into the same segments the application uses; a summary is chosen by 0/1 knapsack under a 15 % length budget; F-score is computed on the 1-second grid against each annotator's summary. TVSum: mean over annotators (each annotator's summary is built from their own scores by the same rule), plus the rank correlations Kendall's tau and Spearman's rho. SumMe: best of the annotators. The two datasets are evaluated separately and never averaged. Each evaluation also reports a seeded random scorer and the unsupervised heuristic on the same videos. **These numbers are not comparable with published ones**: segments come from PySceneDetect rather than KTS, and F-score is measured per second rather than per frame.

**Still to be run by you** (needs the datasets and compute): downloading the datasets, `prepare_dataset`, `train`, `evaluate`, and recording the real results in this README with the command, date, split and config. Until then: not yet measured. The application's checkpoint is trained on one fold's training videos only; training a final model on all videos is not implemented.

## Run the tests

```powershell
cd backend
pytest                    # backend: needs requirements.txt and requirements-ml.txt and FFmpeg
cd ..\frontend
npm run typecheck
npm test
npm run build
```

Tests use `TEST_DATABASE_URL` (SQLite) and temporary folders; they never touch the development database or your real `JWT_SECRET_KEY`. The ML tests skip themselves if PyTorch is not installed. They never download model weights: speech recognition and sentence embeddings are replaced by test doubles (`backend/tests/ml_fakes.py`), OpenCLIP is run with randomly initialised weights, and audio features (librosa), FFmpeg, frame files, scoring, selection, highlight rendering, the worker, the API and training use the real code.

### Verification record

Run on 2026-12-12 on Linux (Python 3.12.3, FFmpeg as installed there, Node as installed there). **Not run on Windows.**

| Check | Result |
|---|---|
| Backend `pytest`, before these changes | 148 passed, 1 warning |
| Backend `pytest`, after | 240 passed, 0 warnings (148 existing tests unchanged and passing, plus 92 new) |
| Frontend `npm run typecheck` | passed |
| Frontend `npm test` | 43 passed (31 existing unchanged and passing, plus 12 new) |
| Frontend `npm run build` | passed |
| `alembic upgrade head` on an empty database, and `alembic check` (models match migrations) | passed (inside the test suite) |
| Live run: real `uvicorn`, real worker, real upload over HTTP | Upload, media processing and an HTTP `Range` request (`206`) worked. The AI analysis failed at the `visual` stage because the model weights could not be downloaded there (the Hub was unreachable); the job stayed `completed` and the analysis showed `failed` as designed |
| Real pretrained Whisper, OpenCLIP and MiniLM weights | **Not run** |
| Training on a real dataset, any accuracy / F-score | **Not run. Not yet measured** |

## Environment variables

All variables are defined in `.env.example` (copy it to `.env`). **Every variable except `REFRESH_TOKEN_EXPIRE_DAYS` and `YOUTUBE_API_KEY` is read by code.** A blank value means "use the default". Those two are defined for later and ignored. A relative SQLite path is resolved from the repository root, so the commands work from any folder.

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
| `ANALYSIS_ENABLED` | Run the AI analysis after media processing (default `true`) | AI analysis |
| `ML_DEVICE` | `auto` (default), `cpu` or `cuda` | AI analysis |
| `WHISPER_MODEL_SIZE` | `tiny`, `base` (default) or `small` | AI analysis |
| `WHISPER_LANGUAGE` | Spoken language code (for example `en`); empty detects it | AI analysis |
| `CLIP_MODEL_NAME`, `CLIP_PRETRAINED` | OpenCLIP architecture and weights tag (defaults `ViT-B-32`, `laion2b_s34b_b79k`) | AI analysis |
| `TEXT_MODEL_NAME` | Sentence-embedding model (default `sentence-transformers/all-MiniLM-L6-v2`) | AI analysis |
| `CHECKPOINT_PATH` | Trained checkpoint; empty means `DATA_DIR/checkpoints/vidfuse.pt`. A missing file means the heuristic is used | AI analysis |
| `SUMMARY_BUDGET_RATIO` | Share of the video kept as highlights, above 0 up to 0.5 (default 0.15) | AI analysis |
| `SEGMENT_MAX_SECONDS`, `HIGHLIGHT_MIN_SECONDS` | Longest selectable segment (default 10) and shortest clip (default 2), in seconds | AI analysis |
| `SUMMARY_MAX_SENTENCES` | Most sentences in the text summary, 1 to 20 (default 5) | AI analysis |
| `ASSET_TOKEN_EXPIRE_MINUTES` | Lifetime of playback and download links, 1 to 120 (default 10) | AI analysis |
| `YOUTUBE_API_KEY` | Optional free key, metadata only | Phase 9 |
| `VITE_API_BASE_URL` | Backend URL seen by the frontend; empty uses the dev proxy (see `frontend/PHASE3.md`) | Phase 3 |

## Repository layout

```
ENV-CONTRACT.md  README.md  .gitignore  .env.example
requirements.txt        backend dependencies (pinned)
requirements-ml.txt     ML / media dependencies (pinned)
frontend/               React + TypeScript + Vite app
  src/pages/            Dashboard, Login, Register, Profile, VideoPage (results)
  src/components/       UploadPanel, RecentSummaries, SecureVideo, ...
  src/api/              typed API client (videos.ts, labels.ts, contract.ts)
backend/
  app/main.py           FastAPI app, CORS, routers
  app/api/              auth, health, videos (upload, stream, downloads, delete), jobs, analysis
  app/worker.py         worker process: media jobs, then AI analyses
  app/media/            ffmpeg.py (probe, frames, audio, highlight), scenes.py, pipeline.py
  app/ml/               grid, features, visual, audio, speech, text, scoring, selection, summary,
                        analysis (orchestrator), model, checkpoint, datasets, evaluate, train,
                        prepare_dataset, infer
  app/services/         job_service, analysis_service, video_service (upload, delete), file_access
  app/models/           user, video, job, video_media, video_analysis
  app/schemas/          auth, job, analysis
  app/core/             config.py (the only module that reads configuration), security.py
  app/db/               SQLAlchemy Base, engine, session
  alembic/              migrations
  tests/                pytest suite
data/                   git-ignored: uploads, processed results, checkpoints, datasets, features, runs
```

The training and feature code lives in `backend/app/ml/` rather than a top-level `ml/` folder, because the worker and the training scripts must share exactly the same extractors.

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
| OpenCLIP ViT-B/32 **pretrained weights** | Depends on the specific weights | **Unverified.** Must be checked before download. |
| Whisper model weights (via faster-whisper) | Not checked | **Unverified.** Check before download. |
| all-MiniLM-L6-v2 | Not checked | **Unverified.** Check before download. |
| TVSum videos | CC-BY 3.0 according to the dataset repository's README | Read from that README on 2026-12-12; annotation terms not separately verified |
| SumMe | Not checked | **Unverified.** Read the terms on the official page before download |

Added with media processing and AI analysis (licences from installed package metadata, checked 2026-12-12):

| Item | Licence | Note |
|---|---|---|
| scenedetect-headless 0.7.4 | BSD-3-Clause | Official headless build of PySceneDetect |
| opencv-python-headless 5.1.0.95 | Apache-2.0 | Wheels bundle third-party binaries, including FFmpeg (LGPL); see `cv2/LICENSE-3RD-PARTY.txt` |
| numpy 2.5.5 | BSD-3-Clause and other permissive licences | |
| click, colorama (dependencies) | BSD | |
| platformdirs (dependency) | MIT | |
| tqdm (dependency) | MPL-2.0 and MIT | |
| pillow 13.0.0 | MIT-CMU (HPND-style) | Used to open frame images |
| soundfile 0.14.0, huggingface_hub 2.7.0, transformers 5.27.1, ctranslate2 4.9.2 (dependencies) | BSD / Apache-2.0 / MIT, as reported by installed metadata | |
| FFmpeg program (installed separately, not part of this repository) | LGPL or GPL, depending on the build. The gyan.dev builds are GPLv3 | Run as a separate program. Check the terms before redistributing it |

## Known limits

- The project targets local development. No deployment configuration exists, by design.
- YouTube support is planned as metadata plus user-uploaded video only.
- Limits: 15 minutes and 500 MB per video (configurable). There is no per-user storage quota or upload rate limit.
- Sampled frames add to disk use: up to 900 images for a 15-minute video at the default interval, plus the analysis outputs.
- One job is processed at a time. Processing speed has not been benchmarked.
- A video whose damaged parts FFmpeg can conceal may still be processed.
- If the server is killed during an upload, a `.part` file can remain under `DATA_DIR/uploads/`; it is safe to delete.
- Playback uses the original file. Browsers cannot play every codec (MKV and some others); a browser-friendly copy is not made. The highlight video is always H.264/AAC MP4. Playback in a real browser has not been tested here.
- The text summary is extractive. Whisper can make mistakes, especially with noise, music or accents; the transcript is whatever the model heard.
- Until a trained checkpoint is installed, important moments come from an unsupervised heuristic. It is explainable but it is not a learned model of what people find important.
- A trained checkpoint is tied to the exact extractor settings and library versions it was trained with; upgrading `open_clip_torch`, `sentence-transformers` or `librosa` makes it unusable until retrained.
- Playback and download links carry a short-lived token in the URL.
- SQLite is for local development. Behaviour on PostgreSQL has not been tested.
- Windows: written to work (paths, process handling, FFmpeg filter scripts), but **not run on Windows**.
- Hardware performance: **not yet benchmarked.**

## Troubleshooting

| Problem | What to do |
|---|---|
| Dashboard says videos are waiting and the worker is not running | Read the backend terminal. Usual causes: FFmpeg not on PATH (set `FFMPEG_PATH`), the database not migrated (`alembic upgrade head`), a media library missing |
| AI analysis stays **queued** | The AI libraries are not installed in the worker's environment (`pip install -r requirements-ml.txt`). The video page names the missing ones; the worker also logs them |
| Analysis fails at `visual`, `text` or `loading` with "could not be loaded" | First run needs internet to download the models. Connect, then **Retry analysis** |
| Analysis fails: "trained with different feature extractors" | The checkpoint does not match your current model settings or library versions. Retrain it, restore the matching settings, or remove the checkpoint to use the heuristic |
| No transcript | The video has no audio, no speech was detected, or speech recognition failed (the page says which). A larger `WHISPER_MODEL_SIZE` may help |
| `ML_DEVICE=cuda` error | No CUDA GPU is visible to PyTorch. Use `auto` or `cpu`, or install a CUDA build of PyTorch |
| Video does not play in the browser | The codec is not supported by browsers (common with MKV). Download the original, or re-export it as MP4 (H.264/AAC) |
| A deleted video's file is still on disk | It was locked by another program. It is listed in `data\pending-deletions.txt` and removed by the worker when it is idle |
| Server refuses to start | `JWT_SECRET_KEY` is missing or shorter than 32 characters |
