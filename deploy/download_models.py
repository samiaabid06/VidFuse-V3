"""Downloads the pretrained models into the image at build time, through the app's own
loaders, so a production analysis never waits for (or fails on) a model download.

Run with PYTHONPATH pointing at the backend folder:  python deploy/download_models.py
"""

from app.core.config import get_settings
from app.ml.speech import load_whisper
from app.ml.text import embed_texts
from app.ml.visual import load_clip

settings = get_settings()
load_whisper(settings, "cpu")
load_clip(settings, "cpu")
embed_texts(["warm-up"], settings.text_model_name, "cpu")
print("Models cached:", settings.whisper_model_size, settings.clip_model_name, settings.text_model_name)
