"""Feature sets and the extraction pipeline shared by the worker, dataset preparation and
training. Every modality carries an explicit boolean mask: missing data is masked, never
replaced by made-up values (ENV-CONTRACT.md, section H)."""

import json
import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from app.core.config import Settings
from app.media.errors import CancelCheck
from app.media.promote import remove_file

logger = logging.getLogger("vidfuse.ml")

AUDIO_FEATURES = ("rms_db", "onset_strength", "spectral_centroid_hz", "zero_crossing_rate",
                  "spectral_flatness")
AUDIO_SAMPLE_RATE = 16000
AUDIO_HOP_LENGTH = 512
FEATURE_FORMAT = 1


@dataclass
class FeatureSet:
    step: float  # grid step in seconds
    visual: np.ndarray  # (n_bins, Dv)
    visual_mask: np.ndarray  # (n_bins,) bool
    audio: np.ndarray  # (n_bins, Da)
    audio_mask: np.ndarray
    text: np.ndarray  # (n_bins, Dt)
    text_mask: np.ndarray
    signature: dict = field(default_factory=dict)

    @property
    def n_bins(self) -> int:
        return len(self.visual_mask)

    def check_shapes(self) -> None:
        n = self.n_bins
        for name in ("visual", "audio", "text"):
            array, mask = getattr(self, name), getattr(self, f"{name}_mask")
            if array.shape[0] != n or mask.shape != (n,) or mask.dtype != bool:
                raise ValueError(f"inconsistent {name} features")


def signature(settings: Settings, versions: dict[str, str]) -> dict:
    """Everything that decides what the feature numbers mean. A checkpoint trained with one
    signature must not be used with another."""
    return {
        "format": FEATURE_FORMAT,
        "grid_seconds": settings.frame_sample_interval_seconds,
        "frame_max_width": settings.frame_max_width,
        "clip_model": settings.clip_model_name,
        "clip_pretrained": settings.clip_pretrained,
        "text_model": settings.text_model_name,
        "audio_features": list(AUDIO_FEATURES),
        "audio_sample_rate": AUDIO_SAMPLE_RATE,
        "audio_hop_length": AUDIO_HOP_LENGTH,
        "versions": versions,
    }


def library_versions() -> dict[str, str]:
    from importlib.metadata import version

    return {name: version(name) for name in ("open_clip_torch", "sentence-transformers", "librosa")}


def save_features(fs: FeatureSet, path: Path) -> None:
    np.savez_compressed(
        path, visual=fs.visual, visual_mask=fs.visual_mask, audio=fs.audio,
        audio_mask=fs.audio_mask, text=fs.text, text_mask=fs.text_mask,
        meta=np.array(json.dumps({"step": fs.step, "signature": fs.signature})),
    )


def load_features(path: Path) -> FeatureSet:
    with np.load(path, allow_pickle=False) as data:
        meta = json.loads(str(data["meta"]))
        fs = FeatureSet(
            meta["step"], data["visual"], data["visual_mask"], data["audio"],
            data["audio_mask"], data["text"], data["text_mask"], meta["signature"],
        )
    fs.check_shapes()
    return fs


def sanitize(fs: FeatureSet) -> int:
    """Make every stored number finite. A row containing NaN or Inf is masked as missing
    (never repaired with invented values) and its numbers are zeroed. Returns how many rows
    were masked, so the caller can report it."""
    masked = 0
    for name in ("visual", "audio", "text"):
        array, mask = getattr(fs, name), getattr(fs, f"{name}_mask")
        bad = ~np.isfinite(array).all(axis=1)
        if bad.any():
            masked += int((bad & mask).sum())
            array[bad] = 0.0
            mask[bad] = False
    return masked


def speech_coverage(segments: list[dict], step: float, n_bins: int) -> np.ndarray:
    """Fraction (0 to 1) of every bin during which someone is speaking."""
    from app.ml.grid import overlap_matrix

    if not segments:
        return np.zeros(n_bins)
    overlap = overlap_matrix([(s["start"], s["end"]) for s in segments], step, n_bins)
    return np.clip(overlap.sum(axis=1) / step, 0, 1)


def extract_features(
    *, settings: Settings, tools, video: Path, media_dir: Path, work_dir: Path, n_bins: int,
    has_audio: bool, device: str, on_stage: Callable[[str], None], cancel: CancelCheck,
    transcribe: bool = True, models: "object | None" = None,
) -> tuple[FeatureSet, dict, np.ndarray | None]:
    """Extract visual, audio and text features on the shared grid.

    Returns the feature set, a transcript dict {status, language, segments}, and one text
    embedding per transcript segment (None without a transcript). Visual frames
    come from the media pipeline's existing frames.json; no frame is decoded twice.
    `models` lets tests (and long runs) supply already-loaded or fake extractors."""
    from app.media import ffmpeg
    step = settings.frame_sample_interval_seconds
    timeout = settings.media_command_timeout_seconds
    models = models or _DefaultModels()

    on_stage("visual")
    v_feats, v_mask = models.visual(settings, media_dir, n_bins, device, cancel)

    transcript = {"status": "no_audio", "language": None, "segments": []}
    a_feats, a_mask = np.zeros((n_bins, len(AUDIO_FEATURES)), np.float32), np.zeros(n_bins, bool)
    if has_audio:
        on_stage("audio")
        wav = work_dir / "audio.wav"
        ffmpeg.extract_audio(tools, video, wav, AUDIO_SAMPLE_RATE, timeout, cancel)
        a_feats, a_mask = models.audio(wav, step, n_bins, cancel)
        if transcribe:
            on_stage("transcribe")
            transcript = models.speech(wav, settings, device, cancel)
        else:
            transcript = {"status": "no_speech", "language": None, "segments": []}
        # librosa and the speech recogniser have both finished with the file, but on
        # Windows the handle can take a moment to be released, and the work folder
        # cannot be renamed into place while anything inside it is still open.
        if not remove_file(wav):
            logger.warning("The temporary audio file is still in use: %s", wav.name)

    segments = transcript["segments"]
    t_feats, t_mask = models.text_dim_zeros(settings, n_bins)
    seg_embeddings = None
    if segments:
        on_stage("text")
        seg_embeddings = models.embed(segments, settings, device)
        t_feats, t_mask = models.align(segments, seg_embeddings, step, n_bins)
    fs = FeatureSet(step, v_feats, v_mask, a_feats, a_mask, t_feats, t_mask,
                    signature(settings, models.versions()))
    fs.check_shapes()
    sanitize(fs)
    return fs, transcript, seg_embeddings


class _DefaultModels:
    """The real extractors. Imports are lazy so the API works without the ML libraries."""

    def visual(self, settings, media_dir, n_bins, device, cancel):
        from app.ml import visual
        return visual.extract_visual(settings, media_dir, n_bins, device, cancel)

    def audio(self, wav, step, n_bins, cancel):
        from app.ml import audio
        return audio.extract_audio_features(wav, step, n_bins, cancel)

    def speech(self, wav, settings, device, cancel):
        from app.ml import speech
        return speech.transcribe(wav, settings, device, cancel)

    def embed(self, segments, settings, device):
        from app.ml import text
        return text.embed_texts([s["text"] for s in segments], settings.text_model_name, device)

    def align(self, segments, embeddings, step, n_bins):
        from app.ml import text
        return text.align_text(segments, embeddings, step, n_bins)

    def text_dim_zeros(self, settings, n_bins):
        # Masked placeholder only: the mask is all False, so these zeros are never read.
        return np.zeros((n_bins, TEXT_DIM), np.float32), np.zeros(n_bins, bool)

    def versions(self):
        return library_versions()


# all-MiniLM-L6-v2 output size; checked against the real model when it is loaded (text.py).
TEXT_DIM = 384
