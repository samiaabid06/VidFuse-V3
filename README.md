# VidFuse

**Multimodal Video Summarization Platform**

VidFuse is a video analysis platform that combines visual, audio, and speech information to identify important moments and generate concise, timestamped summaries and highlight clips.

Upload a lecture, demo or recording and VidFuse returns a short highlight video, the key moments with
their timestamps, a transcript and a written summary. It is self-hosted, built with open-source
technologies, and needs no paid service.

> **Project status.** The full pipeline is implemented and covered by an automated test suite:
> authentication, upload and validation, background processing, scene detection, visual, audio and
> speech feature extraction, temporal scoring, moment selection, highlight rendering and the result
> interfaces. A temporal-fusion model has been trained and cross-validated on SumMe; see
> [Results on SumMe](#results-on-summe) and [RESEARCH-REPORT.md](RESEARCH-REPORT.md) for the figures,
> the protocol and its limitations. The repository does not ship model weights or a checkpoint, so a
> fresh installation scores with the labelled unsupervised heuristic until one is trained or
> installed. Real uploads have been analysed end to end with the real pretrained weights and the
> trained checkpoint on one Windows machine; see
> [Recorded end-to-end runs](#recorded-end-to-end-runs) for what was and was not checked.

## Overview

A video contains more than images. Its important information can be distributed across:

- **Visual content:** frames, scene changes, and visual patterns.
- **Audio content:** sound activity, loudness, and acoustic changes.
- **Speech and text:** spoken words, transcripts, and their timestamps.

VidFuse processes these modalities on a shared timeline, estimates the importance of video segments, and selects a compact set of moments for a highlight reel. When speech is available, it also creates an extractive text summary from the transcript.

## Key Features

- User registration, login, and authenticated profile access.
- Secure video uploads with file validation and configurable size and duration limits.
- Background media-processing and AI-analysis jobs.
- Video history with processing and analysis status.
- Scene detection and sampled-frame extraction.
- Speech transcription with timestamps.
- Visual, audio, and text feature extraction.
- Important-moment ranking with an explainable scoring method.
- Timestamped moments, keyframes, and an extractive transcript summary.
- Generated highlight clips in H.264/AAC MP4 format.
- Video playback with HTTP byte-range support for seeking.
- Downloads for original videos, transcripts, summaries, and highlights.
- Retry for failed jobs and analysis.
- Video deletion, including associated database records and generated files.

### Feature status

| Feature | Status |
|---|---|
| Accounts, upload, background jobs, history, retry, delete | Implemented |
| Scene detection, transcript, important moments, highlight, text summary | Implemented |
| Temporal-fusion training and evaluation on SumMe | Implemented |
| Training and evaluation on TVSum | Partially implemented: the code supports it, no run has been made |
| Refresh tokens | Planned (`REFRESH_TOKEN_EXPIRE_DAYS` is reserved and ignored) |
| YouTube metadata | Planned (`YOUTUBE_API_KEY` is reserved and ignored) |
| PostgreSQL and production deployment | Planned; development uses SQLite |

## How It Works

The processing workflow is designed as a sequence of independently handled stages.

1. **Upload and validation**  
   MP4, MOV, WebM and MKV files are accepted. The API validates the file type, signature, size, and duration (measured with ffprobe when the file header does not state it, as in browser and screen recordings), then stores the upload and creates a processing job.

2. **Media inspection**  
   FFmpeg probes the video, extracts sampled frames, and records media metadata. PySceneDetect identifies scene boundaries.

3. **Visual feature extraction**  
   OpenCLIP converts sampled frames into visual embeddings.

4. **Audio feature extraction**  
   FFmpeg extracts mono audio. Librosa calculates acoustic features such as loudness, onset strength, spectral centroid, zero-crossing rate, and spectral flatness.

5. **Speech transcription**  
   Faster-Whisper generates timestamped speech segments when speech is present.

6. **Text feature extraction**  
   Sentence Transformers converts transcript segments into text embeddings and aligns them with the shared video timeline.

7. **Temporal scoring and moment selection**  
   The available modality features are aligned on a common time grid. A trained temporal-fusion checkpoint can provide learned importance scores. When no checkpoint is installed, or the model fails while scoring a video (for example, the GPU runs out of memory), VidFuse uses its explicitly labelled unsupervised heuristic instead. An incompatible checkpoint is an error, not a fallback.

8. **Summary and highlight generation**  
   The system creates an extractive summary from sentences of the whole transcript. When speech covers at least a quarter of the video, the highlight is made of whole sentences, chosen by combining the importance scores with how informative each sentence is; otherwise moments are chosen by score alone. The length follows a configurable share of the video; a short video with plenty to say may keep more, up to half of it and at most 45 seconds.

The application reports analysis status separately from media-processing status. A completed upload job does not, by itself, mean that AI analysis has completed.

## Scoring Methods

VidFuse supports two scoring paths:

- **Temporal fusion model:** A PyTorch temporal model that combines visual, audio, and text representations. It is used only when a compatible trained checkpoint is available.
- **Unsupervised heuristic:** Used when no trained checkpoint is available, or when the model could not score a particular video; the result then carries a warning. It combines available signals from the actual extracted features and identifies the method in the result.

Checkpoints are not committed, so a fresh clone starts on the heuristic. To enable the model path,
train a checkpoint or copy one to `data/checkpoints/vidfuse.pt`, or point `CHECKPOINT_PATH` at it.
Every analysis records which method produced it, and a checkpoint whose feature signature does not
match the installed extractors is rejected with an explicit error rather than used silently.

The heuristic is not a trained model. Results produced with it must not be described as predictions from a trained deep-learning model.

The text summary is extractive: it selects sentences from the transcript rather than generating new claims. If the video has no usable speech, the system does not invent a text summary.

## Accounts and Upload Limits

**Accounts.** Uploading needs an account: a name, an email address and a password of 8 to 128
characters with at least one letter and one number. Signing in returns a JWT access token that lasts
15 minutes by default. The browser keeps it in `sessionStorage`, so it survives a refresh and is dropped
when the tab closes. There are no refresh tokens: when it expires, the application asks the user to sign
in again. Every video, job and result is visible only to its owner.

**Uploads.** These are the defaults; the first three can be changed under [Configuration](#configuration).

| Requirement | Default |
|---|---|
| Length | Up to 15 minutes (900 seconds) |
| File size | Up to 500 MB |
| Resolution | Up to 8,847,360 pixels (for example 4096 x 2160) |
| Format | MP4, MOV, WebM or MKV, one file at a time; the contents must match the extension |

Type, size and length are checked during the upload and a refused file is not kept. Damage inside the
video and excessive resolution are found later, when the worker reads it, and appear as a failed job
with its reason.

## Technology Stack

| Layer | Technologies |
|---|---|
| Frontend | React, TypeScript, Vite |
| UI and styling | Hand-written CSS (`frontend/src/styles/global.css`) and the project's own components |
| Backend API | Python, FastAPI, Pydantic |
| Database and migrations | SQLAlchemy, SQLite for local development, Alembic |
| Authentication | JWT, Argon2id password hashing |
| Video processing | FFmpeg, ffprobe, OpenCV, PySceneDetect |
| Visual embeddings | OpenCLIP |
| Speech transcription | faster-whisper |
| Audio features | librosa |
| Text embeddings | Sentence Transformers |
| Temporal model | PyTorch |
| Testing | pytest, Vitest, Testing Library, TypeScript checks |

## Architecture

```text
React + TypeScript frontend
          |
          | HTTP API
          v
      FastAPI backend
          |
          +------ Authentication and user APIs
          |
          +------ Video upload, history and playback APIs
          |
          +------ SQLAlchemy database
          |
          +------ Background worker
                    |
                    +-- Media inspection and scene detection
                    +-- Frame and audio extraction
                    +-- Speech transcription
                    +-- Visual and text embeddings
                    +-- Temporal scoring and selection
                    +-- Summary, keyframes and highlight rendering
```

The worker runs separately from request handling. By default, the backend starts a worker process
automatically. Jobs are stored in the database so that queued work can be recovered after a restart.
Each run writes its artifacts to a staging directory that is renamed into place only once the work is
complete, so an interrupted or failed run is never mistaken for a finished one.

## Getting Started

### Prerequisites

- Python 3.12
- Node.js 22.22.2 or newer
- FFmpeg and ffprobe 6.0 or newer, available on `PATH` (development and testing used 9.0.2)
- Git
- Internet access for the first download of pretrained model weights
- An NVIDIA GPU is optional. CPU execution is also supported, although it may be slower.

On Windows, FFmpeg can be installed with:

```powershell
winget install --id Gyan.FFmpeg -e
```

Open a new terminal after installation and verify:

```powershell
ffmpeg -version
ffprobe -version
```

### 1. Clone the repository

```powershell
git clone https://github.com/samiaabid06/VidFuse-V3.git
cd VidFuse-V3
```

### 2. Set up the Python environment

Run these commands from the repository root:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

For video analysis and ML functionality, install the additional dependencies:

```powershell
pip install -r requirements-ml.txt
```

**NVIDIA GPU users:** Install a PyTorch and torchvision build compatible with the CUDA runtime supported by the local NVIDIA driver, following the official selector at [pytorch.org](https://pytorch.org/get-started/locally/). Do not assume that installing the default PyPI build enables CUDA.

The application may use CPU for components whose separate runtime requirements are not installed. GPU availability in PyTorch does not automatically guarantee GPU support in every ML dependency.

### 3. Configure environment variables

Create the local environment file:

```powershell
Copy-Item .env.example .env
```

Edit `.env` and set a private JWT secret. The placeholder in the template is not a secret: replace it. Generate one with:

```powershell
python -c "import secrets; print(secrets.token_urlsafe(64))"
```

Set `JWT_SECRET_KEY` to the generated value. Do not commit `.env` or expose secrets in screenshots, logs, or source control.

For local SQLite development, use:

```dotenv
DATABASE_URL=sqlite:///./data/vidfuse.sqlite
```

Keep the remaining settings at their defaults unless you need to change them. See [Configuration](#configuration) for every option.

### 4. Install frontend dependencies

From the repository root:

```powershell
cd frontend
npm ci
cd ..
```

### 5. Initialize the database

With the Python virtual environment active:

```powershell
cd backend
alembic upgrade head
```

### 6. Start the backend

Run from the `backend` directory:

```powershell
uvicorn app.main:app --reload
```

By default, the API starts the background worker automatically. To run it yourself, set
`WORKER_AUTOSTART=false` and start `python -m app.worker` from `backend` in another terminal. Videos are
processed one at a time; queued work continues after a restart.

The local API is available at:

- Application API: `http://127.0.0.1:8000`
- Health check: `http://127.0.0.1:8000/api/v1/health`
- Interactive API documentation: `http://127.0.0.1:8000/docs`

### 7. Start the frontend

Open a second terminal, navigate to the repository's `frontend` directory, and run:

```powershell
npm run dev
```

Vite prints the local frontend URL in the terminal (typically `http://localhost:5173`).

## AI Model Downloads

The first real analysis may download pretrained weights for OpenCLIP, faster-whisper, and Sentence Transformers. Internet access is required for the initial download; subsequent runs can use the local model cache.

Model availability, download size, hardware compatibility, and model licences should be checked before production use. The project does not bundle these model weights.

| Purpose | Model | Revision used in development | Licence |
|---|---|---|---|
| Visual embeddings | [laion/CLIP-ViT-B-32-laion2B-s34B-b79K](https://huggingface.co/laion/CLIP-ViT-B-32-laion2B-s34B-b79K) | `1a25a446712b` | MIT |
| Speech recognition (`base`) | [Systran/faster-whisper-base](https://huggingface.co/Systran/faster-whisper-base) | `ebe41f70d5b6` | MIT |
| Text embeddings | [sentence-transformers/all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) | `1110a243fdf4` | Apache-2.0 |

The licences are those stated on the model pages on 2026-12-21. The code does not pin a revision.

## Configuration

Backend settings are read once by `backend/app/core/config.py`, from real environment variables first
and then from `.env` in the repository root. Defaults below apply when a variable is unset or empty.

**General, storage and authentication**

| Variable | Default | Purpose |
|---|---|---|
| `APP_ENV` | `development` | `development`, `test` or `production` |
| `CORS_ORIGINS` | `http://localhost:5173` | Comma-separated list of permitted frontend origins; `*` is rejected |
| `DATABASE_URL` | `sqlite:///./data/vidfuse.sqlite` | SQLAlchemy database connection |
| `TEST_DATABASE_URL` | `sqlite:///./data/test.sqlite` | Database for automated tests; must be SQLite |
| `DATA_DIR` | `./data` | Uploads, processed files, checkpoints and generated outputs |
| `JWT_SECRET_KEY` | none | **Required**, at least 32 characters; signs access tokens |
| `JWT_ALGORITHM` | `HS256` | `HS256`, `HS384` or `HS512` |
| `ACCESS_TOKEN_EXPIRE_MINUTES` | `15` | Access-token lifetime (1 to 1440) |
| `ASSET_TOKEN_EXPIRE_MINUTES` | `10` | Lifetime of playback and download links (1 to 120) |

**Uploads, worker and media processing**

| Variable | Default | Purpose |
|---|---|---|
| `MAX_VIDEO_DURATION_SECONDS` | `900` | Maximum accepted video duration |
| `MAX_VIDEO_SIZE_MB` | `500` | Maximum accepted upload size |
| `MAX_VIDEO_PIXELS` | `8847360` | Largest accepted width x height (4096 x 2160) |
| `WORKER_AUTOSTART` | `true` | Whether the API starts the worker; if `false`, run `python -m app.worker` from `backend` |
| `WORKER_POLL_INTERVAL_SECONDS` | `2` | How often the worker looks for new jobs |
| `JOB_STALE_AFTER_SECONDS` | `300` | A running job without a heartbeat for this long is recovered |
| `JOB_MAX_ATTEMPTS` | `3` | Attempts before a job is marked failed |
| `FFMPEG_PATH` | empty | Path to FFmpeg/ffprobe when they are not on `PATH` |
| `MEDIA_COMMAND_TIMEOUT_SECONDS` | `900` | Time limit for each processing step |
| `FRAME_SAMPLE_INTERVAL_SECONDS` | `1.0` | One frame per interval; also the time grid shared by all features |
| `FRAME_MAX_WIDTH` | `640` | Width that saved frames are scaled down to |
| `SCENE_DETECTION_THRESHOLD` | `27.0` | Lower values find more cuts |
| `SCENE_MIN_LENGTH_SECONDS` | `0.6` | Shortest scene |

**AI analysis**

| Variable | Default | Purpose |
|---|---|---|
| `ANALYSIS_ENABLED` | `true` | Enables or disables AI analysis |
| `ML_DEVICE` | `auto` | `auto`, `cpu` or `cuda` |
| `WHISPER_MODEL_SIZE` | `base` | `tiny`, `base` or `small` |
| `WHISPER_LANGUAGE` | empty | Spoken-language code such as `en`; empty detects it |
| `CLIP_MODEL_NAME` | `ViT-B-32` | OpenCLIP model architecture |
| `CLIP_PRETRAINED` | `laion2b_s34b_b79k` | OpenCLIP pretrained weights identifier |
| `TEXT_MODEL_NAME` | `sentence-transformers/all-MiniLM-L6-v2` | Sentence Transformers model |
| `CHECKPOINT_PATH` | empty | Trained checkpoint; empty means `DATA_DIR/checkpoints/vidfuse.pt` |
| `SUMMARY_BUDGET_RATIO` | `0.30` | Share of the video kept in the highlight (up to 0.5) |
| `SEGMENT_MAX_SECONDS` | `10` | Longest selectable unit |
| `HIGHLIGHT_MIN_SECONDS` | `2` | Shortest highlight clip |
| `SUMMARY_MAX_SENTENCES` | `10` | Most sentences in the text summary (1 to 20) |

`SUMMARY_BUDGET_RATIO` is the one setting whose template value differs from the code default:
`.env.example` sets `0.15`, the ratio used in the SumMe evaluation, while leaving the variable out of
`.env` gives `0.30`. Set it explicitly if you need a particular highlight length.

Changing the embedding models, `FRAME_SAMPLE_INTERVAL_SECONDS` or `FRAME_MAX_WIDTH` makes an existing
checkpoint incompatible.

**Frontend**

Vite reads these from the `frontend` directory (for example `frontend/.env.local`) or from the shell
environment, **not** from the root `.env`. Neither is needed for local development.

| Variable | Default | Purpose |
|---|---|---|
| `VITE_API_BASE_URL` | empty | Empty means same origin, so the Vite proxy forwards `/api`. A full URL calls the backend directly and needs a matching `CORS_ORIGINS`. Never put a secret here: it reaches the browser. |
| `BACKEND_PROXY_TARGET` | `http://127.0.0.1:8000` | Where the Vite development and preview proxy forwards `/api` |

## API Overview

The API is versioned under `/api/v1`. Authenticated endpoints require:

```http
Authorization: Bearer <access_token>
```

Important endpoint groups include:

| Endpoint | Purpose |
|---|---|
| `GET /health` | Check the API and its database connection (no login needed) |
| `POST /auth/register` | Register a user |
| `POST /auth/login` | Authenticate and receive an access token |
| `GET /auth/me` | Get the authenticated user's profile |
| `GET /videos/limits` | Get upload constraints |
| `POST /videos` | Upload a video |
| `GET /jobs` | List the user's processing history |
| `GET /jobs/{job_id}` | Get job status |
| `POST /jobs/{job_id}/retry` | Retry a failed processing job |
| `GET /jobs/{job_id}/media` | Get media metadata |
| `GET /analysis/capabilities` | See whether AI analysis can run and whether a checkpoint is installed |
| `GET /jobs/{job_id}/analysis` | Get AI analysis results |
| `GET /jobs/{job_id}/analysis/transcript` | Get timestamped transcript segments |
| `POST /jobs/{job_id}/analysis/retry` | Retry a failed analysis |
| `POST /videos/{video_id}/access-token` | Create a short-lived media access token |
| `GET /videos/{video_id}/stream` | Stream the original video |
| `GET /videos/{video_id}/highlight` | Stream the generated highlight |
| `GET /videos/{video_id}/keyframes/{index}` | Get the keyframe of one moment |
| `GET /videos/{video_id}/download/{kind}` | Download `original`, `transcript`, `summary` or `highlight` |
| `DELETE /videos/{video_id}` | Delete a video and its associated data |

See the interactive API documentation at `/docs` for request schemas, response models, and the full endpoint list.

## Testing and Verification

Run backend tests from the `backend` directory:

```powershell
pytest
```

Run frontend checks from the `frontend` directory:

```powershell
npm run typecheck
npm test
npm run build
```

With the backend running, `npm run check:api` also compares the frontend's assumptions with the live
OpenAPI schema.

Last recorded results (2026-12-21, Windows 11, Python 3.12.10, Node.js 26.15.0):

| Check | Result |
|---|---|
| `pytest` | 304 passed, 1 skipped (symbolic links are not permitted on the test machine) |
| `npm run typecheck` | No errors |
| `npm test` | 52 passed |
| `vite build` | Succeeded |

The backend suite covers authentication and user isolation, upload validation, the job and analysis
lifecycle including retries and cancellation, media processing, selection and alignment, the API
schemas, and the filesystem behaviour of the worker. The frontend suite covers the upload flow, every
job and analysis state, polling, playback, transcript and summary rendering, retry and delete, and the
homepage FAQ.

The automated test suite uses isolated test databases and temporary storage. ML tests use test
doubles or synthetic inputs for selected model components; passing these tests does not prove that
every real pretrained model has completed an end-to-end analysis.

### Recorded end-to-end runs

On 2026-12-21, real uploads were processed by the running application with the real pretrained
weights and the trained checkpoint. The figures come from the application's database and output files.

| Video | Length | Resolution | Transcript | Scoring | Highlight |
|---|---|---|---|---|---|
| Lecture excerpt | 52.4 s | 640 x 360 | `ok`, English | Trained model | 25.4 s, 3 moments |
| Narrated product demo | 60.0 s | 1728 x 1080 | `ok`, English | Trained model | 29.9 s, 3 moments |
| Computing explainer, first 30 s | 30.0 s | 1280 x 720 | `ok`, English | Trained model | 12.7 s, 1 moment |
| Product launch video, several speakers | 60.0 s | 1280 x 720 | `ok`, English | Trained model | 29.4 s, 3 moments |
| Computing explainer, 2 minutes | 120.0 s | 1280 x 720 | `ok`, English | Trained model | 44.8 s, 4 moments |
| Generated test pictures and tones (WebM) | 34.0 s | 640 x 360 | `no_speech` | Trained model | 9.0 s, 3 moments |
| Generated test picture, no audio track (MOV) | 20.0 s | 640 x 360 | `no_audio` | Trained model | 6.0 s, 2 moments |

- **Environment:** Windows 11, NVIDIA GeForce RTX 2050 (`cuda`), Python 3.12.10, PyTorch 2.15.0+cu132,
  OpenCLIP 4.3.0, faster-whisper 1.2.1 (`base`), Sentence Transformers 6.3.0, librosa 1.0.1,
  FFmpeg 9.0.2.
- **Settings:** `SUMMARY_BUDGET_RATIO` 0.30, with the short-video allowance described in
  [How It Works](#how-it-works). The five spoken videos used the sentence-based selection, the other two
  the score-based one.
- **Outcome:** all seven analyses completed on the first attempt without warnings. ffprobe reads every
  highlight as H.264 (with AAC when the source has audio) with the reported duration. Uploading the lecture excerpt a second time
  gave the same moments.
- **In the browser:** for the last five videos the result page was opened in Chromium, both players were
  played, a key moment was selected, every download was fetched, and the page was refreshed. A damaged
  file was reported as failed with its reason, retried and deleted. Registration, sign-in, an invalid
  session, refused uploads and cancelling an upload were checked too, and the layout at widths of 1280,
  768 and 390 pixels.
- **Not covered:** videos longer than two minutes, files near the 500 MB limit, MKV uploads, CPU-only
  analysis, languages other than English, highlight quality as judged by people, and browsers other than
  Chromium.

## Dataset Preparation and Model Training

Training is an offline, optional workflow. Uploading a video never starts training, and the
application does not need a checkpoint: without one it uses the labelled unsupervised heuristic.

### Datasets, attribution and terms

| Dataset | Source | Citation |
|---|---|---|
| **TVSum** (supported, not yet used) | https://github.com/yalesong/tvsum , download page http://people.csail.mit.edu/yalesong/tvsum/ | Song, Vallmitjana, Stent, Jaimes. *TVSum: Summarizing Web Videos Using Titles.* CVPR 2015. |
| **SumMe** (used for all results) | https://data.vision.ee.ethz.ch/cvl/SumMe/SumMe.zip | Gygli, Grabner, Riemenschneider, Van Gool. *Creating Summaries from User Videos.* ECCV 2014. |

TVSum's own README limits it to approved non-commercial research and forbids redistribution.
Read each provider's terms before downloading. The datasets are for research use, are never
committed (`data/` is git-ignored) and their videos must not be redistributed unless the terms allow it.
Nothing is downloaded at application start-up.

### Windows PowerShell commands (from the repository root, `.venv` active)

```powershell
# SumMe: downloads and extracts to data\datasets\summe
powershell -ExecutionPolicy Bypass -File scripts\download_datasets.ps1 -Dataset summe
# TVSum: prints the official links. Download the archive yourself and unpack it into
# data\datasets\tvsum. It contains further zip files; the data and video ones must be extracted too:
powershell -ExecutionPolicy Bypass -File scripts\download_datasets.ps1 -Dataset tvsum
Expand-Archive data\datasets\tvsum\ydata-tvsum50-v1_1\ydata-tvsum50-data.zip -DestinationPath data\datasets\tvsum
Expand-Archive data\datasets\tvsum\ydata-tvsum50-v1_1\ydata-tvsum50-video.zip -DestinationPath data\datasets\tvsum

# Prepare features (same OpenCLIP / librosa / faster-whisper / Sentence-Transformers pipeline as the app)
cd backend
python -m app.ml.prepare_dataset --dataset tvsum --root ..\data\datasets\tvsum --output-dir ..\data\features\tvsum --convert-unsupported
# Train and evaluate every fold (5-fold, video-level splits, seed 12345)
python -m app.ml.train --dataset tvsum --features-dir ..\data\features\tvsum --output-dir ..\data\runs\tvsum --all-folds
# Evaluate one checkpoint on the test split of its fold
python -m app.ml.evaluate --checkpoint ..\data\runs\tvsum\fold0\vidfuse.pt --features-dir ..\data\features\tvsum --dataset tvsum --split-file ..\data\runs\tvsum\fold0\splits.json --output ..\data\runs\tvsum\fold0\eval.json
```
For SumMe, use the same commands with `summe` in place of `tvsum`.
`scripts\run_experiment.ps1 -Dataset summe` (or `tvsum`) runs preparation and cross-validated training in one go.

To analyse one video without the web application, run
`python -m app.ml.infer <video> --output-dir <folder>` from `backend`.

To use a trained model in the app, copy a fold's `vidfuse.pt` to `data\checkpoints\vidfuse.pt` (or set `CHECKPOINT_PATH`).

### Evaluation protocol
Video-level k-fold (train / validation / test never share a video); the best epoch is chosen on
validation F-score. Summaries are chosen by 0/1 knapsack under a 15 % budget on a 1-second grid.
Reported per dataset (never mixed): F-score, precision, recall, temporal coverage, and for TVSum
Kendall tau / Spearman rho; TVSum averages over annotators, SumMe takes the best annotator.
The model is compared with the heuristic and a random baseline in `results.json` / `cv_summary.json`.
Segments come from PySceneDetect (not KTS) and F-score is computed on a 1-second grid, so numbers
must not be compared directly with published papers.

### Results on SumMe
A temporal-fusion model has been trained on SumMe (25 videos) under video-level 5-fold
cross-validation (seed 12345, budget ratio 0.15). Mean test F-score 0.4056, against 0.3393 for
the unsupervised heuristic and 0.3612 for a random baseline scored under an identical selection
rule. `data/checkpoints/vidfuse.pt` is fold 4's checkpoint (its own test F-score is 0.4155).
Per-fold figures, the methodology and the limitations of these numbers are in
[RESEARCH-REPORT.md](RESEARCH-REPORT.md); **no benchmark competitiveness is claimed**, and the
protocol differs from published work, so the scores are not directly comparable with papers.

## Reliability Safeguards

- A highlight is verified with ffprobe (H.264, AAC when the source has audio, and a duration matching the chosen moments) before an analysis is marked completed.
- Results are promoted into place by renaming a completed staging directory, so partial output is never published under the final name. Transient filesystem locks during that rename are retried within a bounded, logged window; anything that outlives it is reported and the job is retried.
- Near-duplicate moments are suppressed by a visual-similarity check over the selected segments.
- A checkpoint whose feature signature does not match the installed extractors is rejected with an explicit error.
- When the ML libraries are missing, queued analyses fail with that reason instead of staying queued indefinitely. Install `requirements-ml.txt` and use Retry analysis.
- FFmpeg 6.x and later are supported for rendering; the filter-graph syntax change introduced in FFmpeg 7 is handled. Testing used 9.0.2.
- API error messages do not expose internal filesystem paths; the underlying exception is logged for debugging.

## Current Limitations

- The trained checkpoint was fitted on 25 SumMe videos; its advantage over the unsupervised heuristic is small and not consistent across folds (see RESEARCH-REPORT.md). Without a checkpoint the application uses its labelled unsupervised heuristic and says so.
- SumMe's videos are short and largely speech-free, while the application targets lecture video: the scorer is evaluated on a different domain from the one it is demonstrated on.
- None of the 25 prepared SumMe videos has any transcript data, although transcription was enabled, so the text input of the current checkpoint is effectively untrained, and on the lecture videos inspected its scores followed the audio almost exclusively. What is said influences the highlight through the sentence scores, not through the model.
- The text summary is extractive, not abstractive.
- Speech transcription can contain errors, especially with background noise, music, or accents.
- A video without usable speech does not receive an invented transcript or text summary.
- Model weights are downloaded on first use and are not included in the repository.
- Processing speed and hardware requirements have not yet been benchmarked.
- Local development currently uses SQLite. Production database behaviour must be validated separately.
- Production deployment, persistent object storage, and production worker infrastructure are not configured yet.
- End-to-end analysis has been recorded for a few videos of up to two minutes on one machine; see [Recorded end-to-end runs](#recorded-end-to-end-runs). Videos near the 15-minute limit have not been tested, and the interface has been checked only in Chromium.
- A visually uniform video (one speaker, one fixed shot) cannot avoid near-duplicate moments and keeps its full budget.

## Troubleshooting

| Symptom | Cause and fix |
|---|---|
| The API stops at start-up with "JWT_SECRET_KEY is not set" | Set `JWT_SECRET_KEY` in `.env` (see [step 3](#3-configure-environment-variables)). A value shorter than 32 characters is refused too. |
| "The database is not up to date" in the backend terminal, or videos stay queued | Run `alembic upgrade head` from `backend`, then restart the API. |
| "FFmpeg was not found" | Install FFmpeg, open a new terminal, or set `FFMPEG_PATH`. Restart the API. |
| "The processing worker is not running" on the dashboard | Read the backend terminal for the reason. With `WORKER_AUTOSTART=false`, start `python -m app.worker`. |
| The analysis fails because of missing libraries | Run `pip install -r requirements-ml.txt`, restart, then use **Retry analysis**. |
| The analysis fails while loading a model | The first analysis downloads model weights: check the internet connection, then use **Retry analysis**. |
| The analysis reports that the checkpoint does not match | The checkpoint was trained with other extractor settings or versions. Restore them, or remove the checkpoint to use the heuristic. |
| "The highlight video could not be created" | The FFmpeg message is in the backend terminal. It is not shown in the browser because it can contain server paths. |
| "Could not reach the VidFuse server" | Check that the API is running on the address in `BACKEND_PROXY_TARGET` or `VITE_API_BASE_URL`. With the latter, `CORS_ORIGINS` must include the frontend's address. |
| Signed out after a while | The access token has expired; see `ACCESS_TOKEN_EXPIRE_MINUTES`. |

## Security Notes

- Passwords are hashed using Argon2id.
- Authenticated resources are scoped to their owning user.
- Media access links use short-lived, video-scoped tokens.
- Keep `.env`, database files, uploaded videos, model caches, and generated outputs out of source control.
- Before public production release, configure HTTPS, production secrets, restrictive CORS, rate limiting, storage access controls, backups, and operational monitoring.

## Repository Structure

```text
VidFuse-V3/
├── backend/
│   ├── app/
│   │   ├── api/          # API routes
│   │   ├── core/         # Configuration and security
│   │   ├── db/           # Database setup
│   │   ├── media/        # FFmpeg and scene processing
│   │   ├── ml/           # Feature extraction, scoring, training and inference
│   │   ├── models/       # Database models
│   │   ├── schemas/      # API schemas
│   │   ├── services/     # Application services
│   │   ├── main.py       # FastAPI application
│   │   └── worker.py     # Background worker
│   ├── alembic/          # Database migrations
│   └── tests/            # Backend tests
├── frontend/
│   ├── PHASE3.md         # Frontend configuration and session notes
│   └── src/
│       ├── api/          # API client
│       ├── auth/         # Session handling and form validation
│       ├── components/   # Reusable UI components
│       ├── pages/        # Application pages
│       ├── styles/       # Global stylesheet
│       └── test/         # Frontend tests
├── scripts/              # Dataset download and experiment scripts
├── data/                 # Local runtime data (not committed)
├── .env.example          # Environment template
├── ENV-CONTRACT.md       # Configuration and engineering contract
├── RESEARCH-REPORT.md    # Methodology, experiments, results and limitations
├── requirements.txt      # Backend dependencies
└── requirements-ml.txt   # ML and media dependencies
```

## Licences

The repository does not have a project licence yet; one should be added before public distribution.

Main dependencies, as stated in their installed package metadata:

| Licence | Packages |
|---|---|
| MIT | FastAPI, Pydantic, SQLAlchemy, Alembic, argon2-cffi, PyJWT, OpenCLIP, faster-whisper, React, React Router, Vite, Vitest |
| BSD | Uvicorn, PyTorch and NumPy (with other permissive licences), torchvision, SciPy, PySceneDetect, PyAV |
| Apache-2.0 | Sentence Transformers, OpenCV, TypeScript |
| ISC | librosa |
| LGPL-3.0 | psycopg |
| OFL-1.1 | Manrope and DM Serif Display fonts |

FFmpeg is installed separately, and its licence depends on the build. Model licences are listed under
[AI Model Downloads](#ai-model-downloads), dataset terms under
[Datasets, attribution and terms](#datasets-attribution-and-terms). Third-party libraries, pretrained model weights, and datasets each retain their own licence and terms. Verify the relevant licences before redistributing or deploying them.

---

**VidFuse** — multimodal video understanding through visual, audio, and textual signals.
