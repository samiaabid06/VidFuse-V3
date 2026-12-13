"""SumMe and TVSum: annotation loaders and prepared per-video records.

The two datasets have different annotations and different evaluation protocols (see
evaluate.py), so they have separate loaders and are never mixed. The datasets themselves are
not part of this repository and are not downloaded by the code (see README.md, 'Datasets').

A prepared record is one .npz per video: the features of features.py plus the labels on the
same time grid. Preparation uses the SAME extractors as inference."""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from app.ml.features import FeatureSet
from app.ml.grid import resample_to_grid


@dataclass
class VideoRecord:
    video_id: str
    dataset: str  # "tvsum" or "summe"
    features: FeatureSet
    target: np.ndarray  # (n_bins,) in [0, 1], training target
    user_scores: np.ndarray  # (n_users, n_bins) per-annotator importance, [0, 1]
    user_summaries: np.ndarray  # (n_users, n_bins) bool, reference summaries
    segments: list[tuple[int, int]]  # selectable units, inclusive bin ranges
    speech_coverage: np.ndarray  # (n_bins,) for the heuristic baseline


def load_tvsum_annotations(tsv: Path) -> dict[str, list[list[float]]]:
    """ydata-tvsum50-anno.tsv: one line per (video, annotator):
    `video_id <TAB> category <TAB> comma-separated importance scores`.
    Returns {video_id: [scores of annotator 1, annotator 2, ...]}."""
    result: dict[str, list[list[float]]] = {}
    for line in tsv.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split("\t")
        if len(parts) < 3 or not parts[2].strip():
            continue
        scores = [float(x) for x in parts[2].split(",") if x.strip()]
        result.setdefault(parts[0], []).append(scores)
    return result


def load_summe_annotations(gt_dir: Path) -> dict[str, np.ndarray]:
    """SumMe GT/<video name>.mat, each with `user_score` of shape (frames, users).
    Returns {video name: (users, frames) array}."""
    from scipy.io import loadmat

    result = {}
    for path in sorted(gt_dir.glob("*.mat")):
        data = loadmat(str(path))
        if "user_score" not in data:
            raise ValueError(f"{path.name} has no 'user_score' (not a SumMe ground-truth file)")
        result[path.stem] = np.asarray(data["user_score"], dtype=np.float64).T
    return result


def unit_interval(x: np.ndarray) -> np.ndarray:
    lo, hi = float(x.min()), float(x.max())
    return np.zeros_like(x) if hi - lo < 1e-9 else (x - lo) / (hi - lo)


def tvsum_labels(per_user: list[list[float]], duration: float, step: float):
    """(user_scores, target) on the grid. Each annotator's scores are spread evenly over the
    video's measured duration, so no frame rate or shot length has to be assumed."""
    users = np.stack([unit_interval(resample_to_grid(np.array(s), duration, step))
                      for s in per_user])
    return users, unit_interval(users.mean(0))


def summe_labels(user_frames: np.ndarray, duration: float, step: float):
    """(user_scores, target) on the grid from SumMe's per-frame user selections."""
    users = np.stack([np.clip(resample_to_grid(u, duration, step), 0, 1) for u in user_frames])
    return users, unit_interval(users.mean(0))


def save_record(path: Path, record: VideoRecord) -> None:
    fs = record.features
    np.savez_compressed(
        path, visual=fs.visual, visual_mask=fs.visual_mask, audio=fs.audio,
        audio_mask=fs.audio_mask, text=fs.text, text_mask=fs.text_mask, target=record.target,
        user_scores=record.user_scores, user_summaries=record.user_summaries,
        segments=np.array(record.segments, dtype=np.int64).reshape(-1, 2),
        speech_coverage=record.speech_coverage,
        meta=np.array(json.dumps({"video_id": record.video_id, "dataset": record.dataset,
                                  "step": fs.step, "signature": fs.signature})),
    )


def load_record(path: Path) -> VideoRecord:
    with np.load(path, allow_pickle=False) as d:
        meta = json.loads(str(d["meta"]))
        fs = FeatureSet(meta["step"], d["visual"], d["visual_mask"], d["audio"], d["audio_mask"],
                        d["text"], d["text_mask"], meta["signature"])
        fs.check_shapes()
        return VideoRecord(
            meta["video_id"], meta["dataset"], fs, d["target"], d["user_scores"],
            d["user_summaries"].astype(bool), [(int(a), int(b)) for a, b in d["segments"]],
            d["speech_coverage"],
        )


def load_records(folder: Path, dataset: str) -> list[VideoRecord]:
    records = [load_record(p) for p in sorted(folder.glob("*.npz"))]
    records = [r for r in records if r.dataset == dataset]
    if not records:
        raise FileNotFoundError(f"No prepared {dataset} records in {folder}. Run prepare_dataset first.")
    return records


def make_splits(video_ids: list[str], n_folds: int, seed: int) -> list[dict]:
    """Video-level k-fold splits: fold k is the test set, the next fold the validation set,
    the rest training. A video is in exactly one of the three sets (no leakage)."""
    if len(video_ids) < 3 or n_folds < 3:
        raise ValueError("need at least 3 videos and 3 folds for train/validation/test")
    ids = sorted(video_ids)
    np.random.default_rng(seed).shuffle(ids)
    folds = [ids[i::n_folds] for i in range(n_folds)]
    splits = []
    for k in range(n_folds):
        val = folds[(k + 1) % n_folds]
        train = [v for j, f in enumerate(folds) if j not in (k, (k + 1) % n_folds) for v in f]
        splits.append({"fold": k, "train": sorted(train), "val": sorted(val), "test": sorted(folds[k])})
    return splits
