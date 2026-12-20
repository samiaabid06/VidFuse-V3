"""Evaluation of importance scores against reference summaries.

Protocol (same selection rule for every scorer, so results are comparable with each other):
  * the video is cut into the same selectable segments the application uses;
  * a summary is chosen by 0/1 knapsack under a budget of `budget_ratio` of the video;
  * F-score is computed on the 1-bin (default 1 second) grid against each reference summary:
      TVSum  mean over annotators (every annotator's summary is built from their own scores
             with the same rule);
      SumMe  maximum over annotators (the protocol in the SumMe paper's evaluation).
  * TVSum additionally reports the rank correlation (Kendall tau and Spearman rho) between
    predicted scores and each annotator's scores, averaged over annotators.
Differences from published numbers: segments come from PySceneDetect, not KTS, and F-score is
computed on a 1-second grid, so results must not be compared directly with papers.
Datasets are evaluated separately and never averaged together."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from app.ml import selection
from app.ml.datasets import VideoRecord


def f_score(predicted: np.ndarray, reference: np.ndarray) -> float:
    overlap = float((predicted & reference).sum())
    if overlap == 0:
        return 0.0
    precision, recall = overlap / predicted.sum(), overlap / reference.sum()
    return 2 * precision * recall / (precision + recall)


def precision_recall(predicted: np.ndarray, reference: np.ndarray) -> tuple[float, float]:
    overlap = float((predicted & reference).sum())
    if overlap == 0:
        return 0.0, 0.0
    return overlap / predicted.sum(), overlap / reference.sum()


def summary_mask(scores: np.ndarray, segments, ratio: float, min_seconds: float, step: float):
    clips = selection.select_clips(scores, segments, ratio, min_seconds, step)
    mask = np.zeros(len(scores), dtype=bool)
    for a, b in clips:
        mask[a: b + 1] = True
    return mask


def reference_summaries(user_scores, segments, ratio, min_seconds, step) -> np.ndarray:
    """TVSum: one reference summary per annotator, built from their own scores."""
    return np.stack([summary_mask(u, segments, ratio, min_seconds, step) for u in user_scores])


def evaluate_record(scores: np.ndarray, record: VideoRecord, ratio: float, min_seconds: float) -> dict:
    from scipy.stats import kendalltau, spearmanr

    step = record.features.step
    predicted = summary_mask(scores, record.segments, ratio, min_seconds, step)
    f_values = [f_score(predicted, ref) for ref in record.user_summaries]
    pr = [precision_recall(predicted, ref) for ref in record.user_summaries]
    if record.dataset == "tvsum":  # mean over annotators
        precision, recall = float(np.mean([p for p, _ in pr])), float(np.mean([r for _, r in pr]))
    else:  # SumMe: the annotator with the best F-score
        precision, recall = pr[int(np.argmax(f_values))]
    out = {"video_id": record.video_id,
           "f_score": float(np.mean(f_values) if record.dataset == "tvsum" else np.max(f_values)),
           "precision": float(precision), "recall": float(recall),
           # share of the video's timeline that the predicted summary covers
           "temporal_coverage": float(predicted.mean())}
    if record.dataset == "tvsum":
        taus, rhos = [], []
        for user in record.user_scores:
            if np.ptp(scores) > 0 and np.ptp(user) > 0:
                taus.append(kendalltau(scores, user).statistic)
                rhos.append(spearmanr(scores, user).statistic)
        out["kendall_tau"] = float(np.mean(taus)) if taus else None
        out["spearman_rho"] = float(np.mean(rhos)) if rhos else None
    return out


def evaluate_records(records: list[VideoRecord], scorer, ratio: float, min_seconds: float) -> dict:
    """`scorer(record) -> (n_bins,) scores`. All records must come from one dataset."""
    datasets = {r.dataset for r in records}
    if len(datasets) != 1:
        raise ValueError("evaluate one dataset at a time; results are never mixed")
    dataset = datasets.pop()
    per_video = [evaluate_record(np.asarray(scorer(r), dtype=np.float64), r, ratio, min_seconds)
                 for r in records]
    result = {"dataset": dataset, "n_videos": len(per_video), "budget_ratio": ratio,
              "f_score_mean": float(np.mean([v["f_score"] for v in per_video])),
              "precision_mean": float(np.mean([v["precision"] for v in per_video])),
              "recall_mean": float(np.mean([v["recall"] for v in per_video])),
              "temporal_coverage_mean": float(np.mean([v["temporal_coverage"] for v in per_video])),
              "per_video": per_video}
    if dataset == "tvsum":
        for key in ("kendall_tau", "spearman_rho"):
            values = [v[key] for v in per_video if v[key] is not None]
            result[f"{key}_mean"] = float(np.mean(values)) if values else None
    return result


def random_scorer(seed: int):
    rng = np.random.default_rng(seed)
    return lambda record: rng.random(record.features.n_bins)


def heuristic_scorer(record: VideoRecord) -> np.ndarray:
    from app.ml import scoring

    return scoring.heuristic_scores(record.features, record.speech_coverage).scores


def model_scorer(loaded):
    from app.ml.checkpoint import predict_scores

    return lambda record: predict_scores(loaded, record.features)


def select_records(records: list[VideoRecord], split_file: Path | None, fold: int, subset: str):
    if split_file is None:
        return records
    splits = json.loads(split_file.read_text(encoding="utf-8"))
    ids = set(next(s for s in splits if s["fold"] == fold)[subset])
    return [r for r in records if r.video_id in ids]


def main(argv: list[str] | None = None) -> int:
    from app.core.config import get_settings
    from app.ml import features
    from app.ml.checkpoint import CheckpointError, load_checkpoint
    from app.ml.datasets import load_records
    from app.ml.devices import resolve_device

    parser = argparse.ArgumentParser(description="Evaluate a checkpoint on prepared records.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--features-dir", type=Path, required=True)
    parser.add_argument("--dataset", choices=["tvsum", "summe"], required=True)
    parser.add_argument("--split-file", type=Path, help="splits.json written by training")
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--subset", choices=["train", "val", "test"], default="test")
    parser.add_argument("--budget-ratio", type=float, default=0.15)
    parser.add_argument("--output", type=Path, help="write the results here as JSON")
    args = parser.parse_args(argv)

    settings = get_settings()
    records = select_records(load_records(args.features_dir, args.dataset), args.split_file,
                             args.fold, args.subset)
    signature = features.signature(settings, features.library_versions())
    try:
        loaded = load_checkpoint(args.checkpoint, signature, resolve_device(settings.ml_device))
    except CheckpointError as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 2
    results = {
        "checkpoint": str(args.checkpoint), "subset": args.subset, "fold": args.fold,
        "model": evaluate_records(records, model_scorer(loaded), args.budget_ratio,
                                  settings.highlight_min_seconds),
        "heuristic_baseline": evaluate_records(records, heuristic_scorer, args.budget_ratio,
                                               settings.highlight_min_seconds),
        "random_baseline": evaluate_records(records, random_scorer(0), args.budget_ratio,
                                            settings.highlight_min_seconds),
    }
    for name in ("model", "heuristic_baseline", "random_baseline"):
        r = results[name]
        print(f"{name}: F-score {r['f_score_mean']:.4f}  precision {r['precision_mean']:.4f}  "
              f"recall {r['recall_mean']:.4f}  coverage {r['temporal_coverage_mean']:.3f}  "
              f"over {r['n_videos']} videos")
    if args.output:
        args.output.write_text(json.dumps(results, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
