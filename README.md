# VidFuse

**Multimodal Video Summarization Platform**

VidFuse is a video analysis platform that combines visual, audio, and speech information to identify important moments and generate concise, timestamped summaries and highlight clips.

The project is built with open-source technologies and is being developed as a final-year B.Tech Computer Science and Engineering project.

> **Project status.** The full pipeline is implemented and covered by an automated test suite:
> authentication, upload and validation, background processing, scene detection, visual, audio and
> speech feature extraction, temporal scoring, moment selection, highlight rendering and the result
> interfaces. A temporal-fusion model has been trained and cross-validated on SumMe; see
> [Results on SumMe](#results-on-summe) and [RESEARCH-REPORT.md](RESEARCH-REPORT.md) for the figures,
> the protocol and its limitations. The repository does not ship model weights or a checkpoint, so a
> fresh installation scores with the labelled unsupervised heuristic until one is trained or
> installed. Analysis of a real uploaded video with real pretrained weights has not yet been recorded
> as a verified end-to-end run; see [Current Limitations](#current-limitations).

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

## How It Works

The processing workflow is designed as a sequence of independently handled stages.

1. **Upload and validation**  
   The API validates the file type, signature, size, and declared duration, then stores the upload and creates a processing job.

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
   The available modality features are aligned on a common time grid. A trained temporal-fusion checkpoint can provide learned importance scores. When no compatible checkpoint is installed, VidFuse uses its explicitly labelled unsupervised heuristic instead.

8. **Summary and highlight generation**  
   The system selects moments within a configurable duration budget, creates an extractive summary from actual transcript sentences, saves keyframes, and renders a highlight video.

The application reports analysis status separately from media-processing status. A completed upload job does not, by itself, mean that AI analysis has completed.

## Scoring Methods

VidFuse supports two scoring paths:

- **Temporal fusion model:** A PyTorch temporal model that combines visual, audio, and text representations. It is used only when a compatible trained checkpoint is available.
- **Unsupervised heuristic:** Used when no trained checkpoint is available. It combines available signals from the actual extracted features and identifies the method in the result.

Checkpoints are not committed, so a fresh clone starts on the heuristic. To enable the model path,
train a checkpoint or copy one to `data/checkpoints/vidfuse.pt`, or point `CHECKPOINT_PATH` at it.
Every analysis records which method produced it, and a checkpoint whose feature signature does not
match the installed extractors is rejected with an explicit error rather than used silently.

The heuristic is not a trained model. Results produced with it must not be described as predictions from a trained deep-learning model.

The text summary is extractive: it selects sentences from the transcript rather than generating new claims. If the video has no usable speech, the system does not invent a text summary.

## Technology Stack

| Layer | Technologies |
|---|---|
| Frontend | React, TypeScript, Vite |
| UI and styling | Tailwind CSS and the project's component system |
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

Edit `.env` and set a private JWT secret. Generate one with:

```powershell
python -c "import secrets; print(secrets.token_urlsafe(64))"
```

Set `JWT_SECRET_KEY` to the generated value. Do not commit `.env` or expose secrets in screenshots, logs, or source control.

For local SQLite development, use:

```dotenv
DATABASE_URL=sqlite:///./data/vidfuse.sqlite
```

Keep the remaining settings at their defaults unless you need to change them. Review `.env.example` for the complete list of supported configuration options.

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

By default, the API starts the background worker automatically.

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

## Configuration

Configuration is read by the backend settings module and supplied through environment variables. The main settings include:

| Variable | Purpose |
|---|---|
| `APP_ENV` | Runtime environment |
| `CORS_ORIGINS` | Comma-separated list of permitted frontend origins |
| `DATABASE_URL` | SQLAlchemy database connection |
| `DATA_DIR` | Location for uploads, processed files, checkpoints, and generated outputs |
| `JWT_SECRET_KEY` | Required secret used to sign access tokens |
| `JWT_ALGORITHM` | JWT signing algorithm |
| `ACCESS_TOKEN_EXPIRE_MINUTES` | Access-token lifetime |
| `MAX_VIDEO_DURATION_SECONDS` | Maximum accepted video duration |
| `MAX_VIDEO_SIZE_MB` | Maximum accepted upload size |
| `WORKER_AUTOSTART` | Whether the API starts the worker automatically |
| `ANALYSIS_ENABLED` | Enables or disables AI analysis |
| `ML_DEVICE` | `auto`, `cpu`, or `cuda` |
| `WHISPER_MODEL_SIZE` | Faster-Whisper model size |
| `CLIP_MODEL_NAME` | OpenCLIP model architecture |
| `CLIP_PRETRAINED` | OpenCLIP pretrained weights identifier |
| `TEXT_MODEL_NAME` | Sentence Transformers model identifier |
| `CHECKPOINT_PATH` | Optional trained temporal-fusion checkpoint |
| `VITE_API_BASE_URL` | API base URL used by the frontend |

See `.env.example` and `backend/app/core/config.py` for defaults and the complete configuration contract.

## API Overview

The API is versioned under `/api/v1`. Authenticated endpoints require:

```http
Authorization: Bearer <access_token>
```

Important endpoint groups include:

| Endpoint | Purpose |
|---|---|
| `POST /auth/register` | Register a user |
| `POST /auth/login` | Authenticate and receive an access token |
| `GET /auth/me` | Get the authenticated user's profile |
| `GET /videos/limits` | Get upload constraints |
| `POST /videos` | Upload a video |
| `GET /jobs` | List the user's processing history |
| `GET /jobs/{job_id}` | Get job status |
| `GET /jobs/{job_id}/analysis` | Get AI analysis results |
| `GET /jobs/{job_id}/analysis/transcript` | Get timestamped transcript segments |
| `POST /jobs/{job_id}/analysis/retry` | Retry a failed analysis |
| `POST /videos/{video_id}/access-token` | Create a short-lived media access token |
| `GET /videos/{video_id}/stream` | Stream the original video |
| `GET /videos/{video_id}/highlight` | Stream the generated highlight |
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

The backend suite covers authentication and user isolation, upload validation, the job and analysis
lifecycle including retries and cancellation, media processing, selection and alignment, the API
schemas, and the filesystem behaviour of the worker. The frontend suite covers the upload flow, every
job and analysis state, polling, playback, transcript and summary rendering, retry and delete.

The automated test suite uses isolated test databases and temporary storage. ML tests use test
doubles or synthetic inputs for selected model components; passing these tests does not prove that
every real pretrained model has completed an end-to-end analysis.

Local environment checks have confirmed that the installed PyTorch build can detect an NVIDIA
GeForce RTX 2050, that the OpenCLIP, librosa, OpenCV, faster-whisper and Sentence Transformers
imports succeed, and that the installed extractor versions match the signature recorded in the
trained checkpoint.

**End-to-end validation with real pretrained weights and a real uploaded video is still required.** Record the operating system, dependency versions, video characteristics, model settings, and actual outcome when that validation is completed.

## Dataset Preparation and Model Training

Training is an offline, optional workflow. Uploading a video never starts training, and the
application does not need a checkpoint: without one it uses the labelled unsupervised heuristic.

### Datasets, attribution and terms

| Dataset | Source | Citation |
|---|---|---|
| **TVSum** (primary) | https://github.com/yalesong/tvsum , download page http://people.csail.mit.edu/yalesong/tvsum/ | Song, Vallmitjana, Stent, Jaimes. *TVSum: Summarizing Web Videos Using Titles.* CVPR 2015. |
| **SumMe** (secondary) | https://data.vision.ee.ethz.ch/cvl/SumMe/SumMe.zip | Gygli, Grabner, Riemenschneider, Van Gool. *Creating Summaries from User Videos.* ECCV 2014. |

Read each provider's terms before downloading. The datasets are for research use, are never
committed (`data/` is git-ignored) and their videos must not be redistributed unless the terms allow it.
Nothing is downloaded at application start-up.

### Windows PowerShell commands (from the repository root, `.venv` active)

```powershell
# SumMe: downloads and extracts to data\datasets\summe
powershell -ExecutionPolicy Bypass -File scripts\download_datasets.ps1 -Dataset summe
# TVSum: prints the official links; download ydata-tvsum50-v1_1.zip yourself, then extract it:
powershell -ExecutionPolicy Bypass -File scripts\download_datasets.ps1 -Dataset tvsum
Expand-Archive data\datasets\ydata-tvsum50-v1_1.zip -DestinationPath data\datasets\tvsum -Force

# Prepare features (same OpenCLIP / librosa / faster-whisper / Sentence-Transformers pipeline as the app)
cd backend
python -m app.ml.prepare_dataset --dataset tvsum --root ..\data\datasets\tvsum --output-dir ..\data\features\tvsum --convert-unsupported
# Train and evaluate every fold (5-fold, video-level splits, seed 12345)
python -m app.ml.train --dataset tvsum --features-dir ..\data\features\tvsum --output-dir ..\data\runs\tvsum --all-folds
# Evaluate one checkpoint on the test split of its fold
python -m app.ml.evaluate --checkpoint ..\data\runs\tvsum\fold0\vidfuse.pt --features-dir ..\data\features\tvsum --dataset tvsum --split-file ..\data\runs\tvsum\fold0\splits.json --output ..\data\runs\tvsum\fold0\eval.json
```
`scripts\run_experiment.ps1 -Dataset tvsum` runs preparation and cross-validated training in one go.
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
- The text summary is extractive, not abstractive.
- Speech transcription can contain errors, especially with background noise, music, or accents.
- A video without usable speech does not receive an invented transcript or text summary.
- Model weights are downloaded on first use and are not included in the repository.
- Processing speed and hardware requirements have not yet been benchmarked.
- Local development currently uses SQLite. Production database behaviour must be validated separately.
- Production deployment, persistent object storage, and production worker infrastructure are not configured yet.
- Real-browser playback and a complete real-video analysis run must be verified before release.
- A visually uniform video (one speaker, one fixed shot) cannot avoid near-duplicate moments and keeps its full budget.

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
│   └── src/
│       ├── api/          # API client
│       ├── components/   # Reusable UI components
│       └── pages/        # Application pages
├── data/                 # Local runtime data (not committed)
├── .env.example          # Environment template
├── ENV-CONTRACT.md       # Configuration and engineering contract
├── RESEARCH-REPORT.md    # Methodology, experiments, results and limitations
├── requirements.txt      # Backend dependencies
└── requirements-ml.txt   # ML and media dependencies
```

## License

A repository-level project licence should be added before public distribution. Third-party libraries, pretrained model weights, and datasets each retain their own licence and terms. Verify the relevant licences before redistributing or deploying them.

---

**VidFuse** — multimodal video understanding through visual, audio, and textual signals.
