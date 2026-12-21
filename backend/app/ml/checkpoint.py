"""Saving and loading trained checkpoints, with everything needed to trust them later.

A checkpoint holds the weights, model configuration, normalisation statistics (computed from
training videos only), the feature-extractor signature it was trained with, the dataset split,
the training configuration and the real evaluation results. Loading uses weights_only=True, so
a checkpoint file cannot run code."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from app.ml.features import FeatureSet
from app.ml.model import ModelConfig, TemporalFusionModel

# Signature keys that must be identical between training and inference.
_MUST_MATCH = ("format", "grid_seconds", "frame_max_width", "clip_model", "clip_pretrained",
               "text_model", "audio_features", "audio_sample_rate", "audio_hop_length", "versions")


class CheckpointError(Exception):
    """The checkpoint cannot be used (unreadable, or trained with different extractors)."""


@dataclass
class Normalizer:
    """Per-feature mean and standard deviation of the audio features (training videos only)."""

    audio_mean: np.ndarray
    audio_std: np.ndarray

    def audio(self, values: np.ndarray) -> np.ndarray:
        return ((values - self.audio_mean) / np.maximum(self.audio_std, 1e-6)).astype(np.float32)


def fit_normalizer(feature_sets: list[FeatureSet]) -> Normalizer:
    rows = [fs.audio[fs.audio_mask] for fs in feature_sets if fs.audio_mask.any()]
    dim = feature_sets[0].audio.shape[1]
    if not rows:
        return Normalizer(np.zeros(dim, np.float32), np.ones(dim, np.float32))
    stacked = np.concatenate(rows)
    return Normalizer(stacked.mean(0).astype(np.float32), stacked.std(0).astype(np.float32))


def save_checkpoint(
    path: Path, model: TemporalFusionModel, normalizer: Normalizer, signature: dict,
    training: dict, evaluation: dict | None, split: dict, commit: str | None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "state_dict": model.state_dict(),
        "model_config": model.cfg.to_dict(),
        "normalizer": {"audio_mean": normalizer.audio_mean.tolist(),
                       "audio_std": normalizer.audio_std.tolist()},
        "signature": signature, "training": training, "evaluation": evaluation,
        "split": split, "code_commit": commit,
    }, path)


class LoadedModel:
    def __init__(self, data: dict, device: str):
        self.info = {k: data[k] for k in ("signature", "training", "evaluation", "split",
                                          "code_commit")}
        cfg = ModelConfig(**data["model_config"])
        self.model = TemporalFusionModel(cfg).to(device)
        self.model.load_state_dict(data["state_dict"])
        self.model.eval()
        self.cfg = cfg
        self.normalizer = Normalizer(np.array(data["normalizer"]["audio_mean"], np.float32),
                                     np.array(data["normalizer"]["audio_std"], np.float32))
        self.device = device

    def predictor(self):
        """A function (feature_set, drop=None) -> scores in [0, 1], one per grid bin."""
        def predict(fs: FeatureSet, drop: str | None = None) -> np.ndarray:
            return predict_scores(self, fs, drop)
        return predict


def predict_scores(loaded: LoadedModel, fs: FeatureSet, drop: str | None = None) -> np.ndarray:
    n, cfg = fs.n_bins, loaded.cfg
    # A modality that is missing (or switched off for explanation) is fully masked; its
    # numbers are never read, so the placeholder zeros carry no information.
    def tensors(name: str, dim: int, values: np.ndarray, mask: np.ndarray):
        if mask.any() and values.shape[1] != dim:
            # Masking it instead would silently score the video without this modality.
            raise CheckpointError(
                f"The checkpoint expects {dim} {name} features per time bin, but {values.shape[1]} "
                "were extracted. Retrain it, or restore the matching settings.")
        if drop == name or not mask.any():
            return np.zeros((n, dim), np.float32), np.zeros(n, bool)
        return values, mask

    v, vm = tensors("visual", cfg.visual_dim, fs.visual, fs.visual_mask)
    a, am = tensors("audio", cfg.audio_dim, loaded.normalizer.audio(fs.audio), fs.audio_mask)
    t, tm = tensors("text", cfg.text_dim, fs.text, fs.text_mask)
    dev = loaded.device
    features = {k: torch.from_numpy(x).unsqueeze(0).to(dev) for k, x in
                (("visual", v), ("audio", a), ("text", t))}
    masks = {k: torch.from_numpy(x).unsqueeze(0).to(dev) for k, x in
             (("visual", vm), ("audio", am), ("text", tm))}
    padding = torch.zeros(1, n, dtype=torch.bool, device=dev)
    with torch.inference_mode():
        return torch.sigmoid(loaded.model(features, masks, padding))[0].cpu().numpy()


def load_checkpoint(path: Path, expected_signature: dict, device: str) -> LoadedModel:
    try:
        data = torch.load(path, map_location=device, weights_only=True)
        loaded = LoadedModel(data, device)
    except Exception as error:
        raise CheckpointError(f"The model checkpoint could not be loaded ({type(error).__name__}).") from error
    trained = loaded.info["signature"]
    different = [k for k in _MUST_MATCH if trained.get(k) != expected_signature.get(k)]
    if different:
        raise CheckpointError(
            "The checkpoint was trained with different feature extractors ("
            + ", ".join(different) + "). Retrain it, or restore the matching settings."
        )
    return loaded
