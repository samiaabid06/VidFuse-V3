<div align="center">

# VidFuse

### Multimodal Video Summarization

Turn long-form video into concise, timestamped highlights with visual, audio, and speech-aware analysis.

[Live Frontend Preview](https://vid-fuse-v3.vercel.app/) · [Source Code](https://github.com/samiaabid06/VidFuse-V3)

</div>

---

## Overview

VidFuse is a multimodal video summarization platform that analyzes a video's visual content, acoustic characteristics, and spoken language to identify important moments. It transforms uploaded recordings into a shorter highlight video supported by key moments, a timestamped transcript, and a concise written summary.

The processing pipeline combines scene analysis, frame-level visual representations, audio features, speech transcription, temporal scoring, and FFmpeg-based video rendering.

> **Deployment note:** The public Vercel URL currently provides the frontend preview. The complete API, background worker, model runtime, and persistent production infrastructure are not represented as a fully deployed public service.

## Key Capabilities

- **Video upload and validation** — accepts supported video formats and validates file signatures, size, duration, and media metadata.
- **Multimodal content analysis** — extracts visual, acoustic, and speech-related signals from uploaded videos.
- **Scene and frame analysis** — detects scene boundaries and samples representative frames.
- **Speech transcription** — generates timestamped speech transcripts using Faster-Whisper.
- **Important-moment selection** — aligns extracted signals over time and ranks candidate segments.
- **Highlight generation** — renders selected segments into an MP4 highlight video.
- **Written summaries** — creates concise, extractive summaries from recognized transcript sentences.
- **Key moments and keyframes** — presents selected moments with timestamps and representative frames.
- **Video library** — provides upload history, processing status, retry, and deletion workflows.
- **Playback and downloads** — supports highlight playback, timestamp navigation, and downloads of available outputs.
- **Account authentication** — includes registration, login, and authenticated profile access with owner-scoped resources.

## How It Works

```mermaid
flowchart TD
    A[Video Upload] --> B[Validation and Media Inspection]
    B --> C[Scene Detection and Frame Sampling]
    B --> D[Audio Extraction]
    C --> E[Visual Feature Extraction]
    D --> F[Acoustic Feature Extraction]
    D --> G[Speech Transcription]
    G --> H[Text Feature Extraction]
    E --> I[Temporal Alignment and Scoring]
    F --> I
    H --> I
    I --> J[Important Moment Selection]
    J --> K[Highlight Rendering]
    G --> L[Transcript and Extractive Summary]
    J --> M[Key Moments and Keyframes]
    K --> N[Video Results]
    L --> N
    M --> N
```

### Processing Pipeline

1. **Ingestion:** The API validates the uploaded file, checks media metadata with `ffprobe`, and prepares it for processing.
2. **Scene analysis:** PySceneDetect identifies scene boundaries, while OpenCV supports frame extraction and image processing.
3. **Visual representation:** OpenCLIP generates visual embeddings for sampled frames.
4. **Audio analysis:** Librosa extracts acoustic features from the audio stream.
5. **Speech understanding:** Faster-Whisper transcribes spoken content and returns timestamped segments.
6. **Text representation:** Sentence Transformers generates sentence-level text embeddings.
7. **Temporal scoring:** Extracted signals are aligned across the video timeline. The scoring stage uses a compatible trained temporal-fusion checkpoint when one is available; otherwise, it uses the implemented unsupervised heuristic fallback.
8. **Selection and rendering:** The system selects candidate intervals, applies duration constraints, and uses FFmpeg to render the final highlight.
9. **Results:** The application presents the highlight, key moments, transcript, keyframes, and extractive written summary.

## Machine Learning

VidFuse uses a combination of pretrained feature extractors and a temporal moment-scoring approach.

| Component | Model / Technology | Purpose |
|---|---|---|
| Visual features | OpenCLIP — `laion/CLIP-ViT-B-32-laion2B-s34B-b79K` | Frame-level visual embeddings |
| Speech recognition | Faster-Whisper — `base` | Timestamped speech transcription |
| Text features | `sentence-transformers/all-MiniLM-L6-v2` | Sentence embeddings |
| Acoustic features | Librosa | Audio and acoustic descriptors |
| Scene detection | PySceneDetect | Scene boundary detection |
| Moment scoring | Temporal-fusion checkpoint with heuristic fallback | Importance scoring over time |
| Video processing | FFmpeg, ffprobe, OpenCV | Media inspection, extraction, and rendering |

### Model Runtime

The temporal-fusion model is designed to use a compatible trained checkpoint. Checkpoints are validated against the expected feature signature before use. A compatible checkpoint is not bundled in the repository; a fresh installation therefore uses the clearly identified heuristic fallback until a checkpoint is supplied.

The transcript summary is extractive: it selects relevant sentences from the generated transcript rather than generating new prose with a large language model.

### Training and Evaluation

The temporal-fusion model was evaluated using the SumMe benchmark:

- **Dataset:** SumMe (25 videos)
- **Evaluation:** Five-fold video-level cross-validation
- **Random seed:** `12345`
- **Summary budget:** 15%
- **Mean F-score:** `0.4056`
- **Heuristic baseline:** `0.3393`
- **Random baseline:** `0.3612`

These figures describe the documented experimental setup and should not be interpreted as a direct state-of-the-art comparison. SumMe does not provide speech transcripts for the training videos, so the text feature pathway is not meaningfully trained by this experiment. TVSum support exists in the project, but a TVSum evaluation is not included in these results.

## Technology Stack

| Layer | Technologies |
|---|---|
| Frontend | React, TypeScript, Vite, CSS |
| Backend API | Python, FastAPI, Pydantic |
| Data layer | SQLAlchemy, SQLite, Alembic |
| Authentication | JWT, Argon2id password hashing |
| Video processing | FFmpeg, ffprobe, OpenCV |
| Scene analysis | PySceneDetect |
| Machine learning | PyTorch, OpenCLIP, Faster-Whisper, Sentence Transformers |
| Audio processing | Librosa |
| Testing | pytest, Vitest, Testing Library, TypeScript checks |

## Architecture

VidFuse is organized into a frontend application, a FastAPI backend, a persistence layer, and a background media-processing pipeline.

- **Frontend:** handles authentication, video uploads, processing status, history, and result playback.
- **API:** exposes versioned authentication, upload, analysis, and video-resource endpoints.
- **Persistence:** stores user and video-processing metadata through SQLAlchemy and Alembic.
- **Worker:** processes queued jobs outside the request-response cycle.
- **Media and ML pipeline:** extracts features, scores moments, selects intervals, and renders highlight media.
- **Storage:** manages uploaded source media and generated artifacts through the configured data directory.

## Local Development

### Prerequisites

- Python 3.12
- Node.js 22 or later
- npm
- FFmpeg and ffprobe
- Git

An NVIDIA GPU is optional. CPU execution is supported but can be considerably slower for model inference.

### 1. Clone the repository

```bash
git clone https://github.com/samiaabid06/VidFuse-V3.git
cd VidFuse-V3
```

### 2. Configure the backend

Create and activate a virtual environment:

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Install backend dependencies:

```bash
pip install -r backend/requirements.txt
```

Create your local environment file from the example:

```powershell
Copy-Item .env.example .env
```

Set a strong, unique `JWT_SECRET_KEY` in `.env`. Do not commit real secrets.

### 3. Configure the frontend

```bash
cd frontend
npm install
cd ..
```

Set `VITE_API_BASE_URL` in the frontend environment to the URL of your local API, normally:

```env
VITE_API_BASE_URL=http://localhost:8000
```

### 4. Prepare the database

Run the backend migrations using the project's Alembic configuration:

```bash
cd backend
alembic upgrade head
```

### 5. Start the services

In one terminal, start the API from the backend directory:

```bash
uvicorn app.main:app --reload
```

In another terminal, start the frontend:

```bash
cd frontend
npm run dev
```

Run the project's background worker using the worker entry point configured in the backend. The worker must be running for queued video jobs to be processed.

The API's interactive documentation is available at:

```text
http://localhost:8000/docs
```

> Model weights may be downloaded by the relevant libraries on first use. Confirm that FFmpeg and ffprobe are available on your system `PATH` before processing videos.

## Configuration

Runtime configuration is managed through environment variables. Start with `.env.example` and keep secrets in the local `.env` file.

Common settings include:

| Variable | Purpose |
|---|---|
| `JWT_SECRET_KEY` | Signs authentication tokens; set a private value locally |
| `DATA_DIR` | Location for uploaded videos and generated artifacts |
| `MAX_VIDEO_DURATION_SECONDS` | Maximum accepted video duration |
| `MAX_VIDEO_SIZE_MB` | Maximum upload size |
| `ML_DEVICE` | Selects the inference device, such as automatic, CPU, or CUDA |
| `WHISPER_MODEL_SIZE` | Faster-Whisper model size |
| `VITE_API_BASE_URL` | Backend API base URL used by the frontend |

The default application limits documented in the current configuration are 15 minutes and 500 MB. Actual processing time depends on video properties, selected models, and available hardware.

## API

The backend exposes versioned REST endpoints under `/api/v1`.

Core authentication routes include:

| Method | Endpoint | Purpose |
|---|---|---|
| `POST` | `/api/v1/auth/register` | Create an account |
| `POST` | `/api/v1/auth/login` | Authenticate and receive an access token |
| `GET` | `/api/v1/auth/me` | Retrieve the authenticated profile |

Additional video and analysis routes handle uploads, processing status, history, results, retries, and resource management. For the complete request and response schemas, run the backend and open `/docs`.

## Verification

The recorded automated verification for the current codebase includes:

- **Backend:** 304 tests passed, 1 skipped.
- **Frontend:** 52 tests passed.
- **Type checking:** completed without reported TypeScript errors.
- **Production frontend build:** completed successfully.

Recorded end-to-end browser checks covered registration and login, upload workflows, processing and result views, downloads, playback, refresh, retry, deletion, and responsive layouts.

Real-media end-to-end runs were recorded on Windows 11 with an NVIDIA RTX 2050 and CUDA. The tested sample videos were up to two minutes long and completed successfully in the recorded runs. This verification does not establish performance or reliability for every supported format, maximum-size upload, long-duration video, CPU-only environment, or language.

## Current Scope and Operational Notes

- The Vercel URL is a frontend preview; a complete public backend, worker, and persistent production storage deployment is not currently claimed.
- The documented end-to-end media runs cover samples up to two minutes; the configured upload-duration limit is not a performance guarantee for the full duration.
- A compatible temporal-fusion checkpoint is not included in the repository; fresh setups use the heuristic scoring fallback.
- Transcript quality depends on audio clarity and the speech-recognition model. Videos without speech do not produce a meaningful speech transcript.
- Written summaries are extractive and depend on the available transcript.
- Local development uses SQLite and local file storage. Production database, durable object storage, and worker infrastructure require deployment-specific configuration.
- Automated test success and recorded sample runs do not guarantee identical output quality for every video.

## Repository Structure

```text
VidFuse-V3/
├── backend/          # FastAPI application, ML pipeline, worker, and tests
├── frontend/         # React + TypeScript application
├── scripts/          # Development and verification scripts
├── docs/             # Project documentation
├── .env.example      # Environment configuration template
├── RESEARCH-REPORT.md
└── README.md
```

## License

MIT License

Copyright (c) 2026 VidFuse contributors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
