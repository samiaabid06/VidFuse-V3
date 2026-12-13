# VidFuse

**Multimodal Video Summarization Platform**

VidFuse is a video analysis platform that combines visual, audio, and speech information to identify important moments and generate concise, timestamped summaries and highlight clips.

The project is built with open-source technologies and is being developed as a final-year B.Tech Computer Science and Engineering project.

> **Project status:** The application, authentication, upload workflow, background processing, and analysis interfaces are implemented. The real pretrained-model pipeline is now being prepared for end-to-end validation on Windows. No custom fusion model has been trained and no benchmark results are claimed.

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

The worker runs separately from request handling. By default, the backend starts a worker process automatically. Jobs are stored in the database so that queued work can be recovered after a restart.

## Getting Started

### Prerequisites

- Python 3.12
- Node.js 22.22.2 or newer
- FFmpeg and ffprobe 6.0 or newer, available on `PATH`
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

The automated test suite uses isolated test databases and temporary storage. ML tests use test doubles or synthetic inputs for selected model components; passing these tests does not prove that every real pretrained model has completed an end-to-end analysis.

Local environment checks have confirmed that the installed PyTorch build can detect an NVIDIA GeForce RTX 2050 and that the OpenCLIP, librosa, OpenCV, faster-whisper, and Sentence Transformers Python imports succeed.

**End-to-end validation with real pretrained weights and a real uploaded video is still required.** Record the operating system, dependency versions, video characteristics, model settings, and actual outcome when that validation is completed.

## Dataset Preparation and Model Training

Training is an offline workflow. It does not run automatically when a user uploads a video.

The repository includes utilities for preparing features, training the temporal-fusion model, evaluating a checkpoint, and running inference. TVSum and SumMe are supported as dataset preparation targets.

Before downloading or using either dataset:

- Read and follow the dataset provider's terms.
- Keep downloaded datasets out of source control.
- Do not redistribute dataset videos unless the applicable terms permit it.
- Use the same feature extractors and settings for training and inference.

The training and evaluation workflow is documented in the source modules under `backend/app/ml/`. No real dataset training run or benchmark result is currently claimed. Any future reported metric should include the dataset, split, configuration, evaluation protocol, and date.

## Current Limitations

- No custom temporal-fusion checkpoint has been trained yet. Without one, the application uses its labelled unsupervised heuristic.
- The text summary is extractive, not abstractive.
- Speech transcription can contain errors, especially with background noise, music, or accents.
- A video without usable speech does not receive an invented transcript or text summary.
- Model weights are downloaded on first use and are not included in the repository.
- Processing speed and hardware requirements have not yet been benchmarked.
- Local development currently uses SQLite. Production database behaviour must be validated separately.
- Production deployment, persistent object storage, and production worker infrastructure are not configured yet.
- Real-browser playback and a complete real-video analysis run must be verified before release.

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
├── requirements.txt      # Backend dependencies
└── requirements-ml.txt   # ML and media dependencies
```

## License

A repository-level project licence should be added before public distribution. Third-party libraries, pretrained model weights, and datasets each retain their own licence and terms. Verify the relevant licences before redistributing or deploying them.

---

**VidFuse** — multimodal video understanding through visual, audio, and textual signals.
