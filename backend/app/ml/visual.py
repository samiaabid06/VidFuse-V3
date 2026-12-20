"""Visual features: OpenCLIP image embeddings of the frames the media pipeline already saved."""

import json
from pathlib import Path

import numpy as np

from app.core.config import Settings
from app.media.errors import CancelCheck, Cancelled, MediaError
from app.ml.devices import free_gpu_memory
from app.ml.grid import time_to_bin

_BATCH = 32


def load_clip(settings: Settings, device: str):
    """Returns (model, preprocess). Weights are downloaded once from the Hugging Face hub and
    cached by open_clip (see README, 'Model downloads')."""
    import open_clip

    try:
        model, _, preprocess = open_clip.create_model_and_transforms(
            settings.clip_model_name, pretrained=settings.clip_pretrained, device=device
        )
    except Exception as error:  # no internet on the first run, unknown model name, ...
        raise MediaError(
            "The visual AI model (OpenCLIP) could not be loaded. On the first run it is "
            "downloaded from the Hugging Face hub, so check the internet connection, then use "
            "Retry analysis. See 'Model downloads' in the README."
        ) from error
    model.eval()
    return model, preprocess


def extract_visual(
    settings: Settings, media_dir: Path, n_bins: int, device: str, cancel: CancelCheck,
    loader=load_clip,
) -> tuple[np.ndarray, np.ndarray]:
    frames = json.loads((media_dir / "frames.json").read_text(encoding="utf-8"))
    model, preprocess = loader(settings, device)
    try:
        return _embed_frames(model, preprocess, settings, frames, media_dir, n_bins, device, cancel)
    finally:  # only one large model on the GPU at a time
        del model
        free_gpu_memory()


def _embed_frames(model, preprocess, settings, frames, media_dir, n_bins, device, cancel):
    import torch
    from PIL import Image

    step = settings.frame_sample_interval_seconds
    bins = [time_to_bin(f["time"], step) for f in frames]
    out: np.ndarray | None = None
    mask = np.zeros(n_bins, dtype=bool)
    with torch.inference_mode():
        for first in range(0, len(frames), _BATCH):
            if cancel():
                raise Cancelled
            chunk = frames[first: first + _BATCH]
            images = []
            for entry in chunk:
                with Image.open(media_dir / entry["file"]) as image:
                    images.append(preprocess(image.convert("RGB")))
            emb = model.encode_image(torch.stack(images).to(device)).float()
            emb = torch.nn.functional.normalize(emb, dim=-1).cpu().numpy()
            if out is None:
                out = np.zeros((n_bins, emb.shape[1]), dtype=np.float32)
            for offset, vector in enumerate(emb):
                b = bins[first + offset]
                if 0 <= b < n_bins and not mask[b]:
                    out[b], mask[b] = vector, True
    if out is None or not mask.any():
        raise RuntimeError("no frames could be embedded")
    return out, mask
