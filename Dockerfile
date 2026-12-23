# VidFuse-V3 backend: FastAPI API + analysis worker in one container sharing DATA_DIR.
# Runs on any Docker host; set up for a free Hugging Face Space (runs as user 1000, port 7860).
FROM python:3.12-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HOME=/opt/models/hf \
    TORCH_HOME=/opt/models/torch \
    APP_ENV=production \
    DATA_DIR=/data \
    CHECKPOINT_PATH=/app/deploy/checkpoints/vidfuse.pt \
    ML_DEVICE=cpu \
    WORKER_AUTOSTART=true \
    PYTHONPATH=/app/backend

RUN apt-get update \
 && apt-get install -y --no-install-recommends ffmpeg libgomp1 \
 && rm -rf /var/lib/apt/lists/* \
 && useradd -m -u 1000 user \
 && mkdir -p /data /opt/models && chown user:user /data /opt/models

WORKDIR /app

# CPU-only PyTorch first, so the CUDA wheels from PyPI are never pulled in.
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch==2.15.0 torchvision==0.29.2
COPY requirements.txt requirements-ml.txt ./
RUN pip install -r requirements.txt -r requirements-ml.txt

COPY backend ./backend
COPY deploy ./deploy

RUN chmod +x deploy/start.sh
USER user

# Bake the pretrained models into the image, so analyses never wait for a download.
RUN python deploy/download_models.py

ENV PORT=7860
EXPOSE 7860
CMD ["/app/deploy/start.sh"]
