"""Offline training of the temporal fusion model on prepared SumMe or TVSum records.

    python -m app.ml.train --dataset tvsum --features-dir ../data/features/tvsum \\
        --output-dir ../data/runs/tvsum-fold0 [--config run.json] [--epochs 50 ...]

Uploading a video never starts training. Runs on CPU; uses a GPU when ML_DEVICE allows it.
Everything needed to reproduce a run (configuration, seed, split, extractor signature, code
commit) is saved with it. Results come only from the evaluation this script actually runs."""

import argparse
import copy
import json
import subprocess
import sys
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import numpy as np
import torch
from torch import nn

from app.ml import checkpoint, evaluate
from app.ml.datasets import VideoRecord, load_records, make_splits
from app.ml.model import ModelConfig, TemporalFusionModel

MODALITIES = ("visual", "audio", "text")


@dataclass
class TrainConfig:
    dataset: str = "tvsum"
    features_dir: str = ""
    output_dir: str = ""
    fold: int = 0
    n_folds: int = 5
    seed: int = 12345
    epochs: int = 60
    batch_size: int = 4
    learning_rate: float = 1e-4
    weight_decay: float = 1e-2
    hidden: int = 128
    layers: int = 2
    heads: int = 4
    dropout: float = 0.1
    modality_dropout: float = 0.2  # chance of hiding a present modality in a training video
    budget_ratio: float = 0.15
    patience: int = 15  # stop after this many epochs without a better validation F-score
    device: str = "auto"


def collate(records: list[VideoRecord], norm: checkpoint.Normalizer, device: str,
            modality_dropout: float = 0.0, rng: np.random.Generator | None = None):
    """Pad a batch to one length. Missing or dropped modalities are masked, never filled in."""
    longest = max(r.features.n_bins for r in records)
    dims = {"visual": records[0].features.visual.shape[1], "audio": records[0].features.audio.shape[1],
            "text": records[0].features.text.shape[1]}
    features = {m: np.zeros((len(records), longest, d), np.float32) for m, d in dims.items()}
    masks = {m: np.zeros((len(records), longest), bool) for m in MODALITIES}
    padding = np.ones((len(records), longest), bool)
    target = np.zeros((len(records), longest), np.float32)
    for i, r in enumerate(records):
        fs, n = r.features, r.features.n_bins
        arrays = {"visual": fs.visual, "audio": norm.audio(fs.audio), "text": fs.text}
        present = {"visual": fs.visual_mask, "audio": fs.audio_mask, "text": fs.text_mask}
        for m in MODALITIES:
            hide = rng is not None and modality_dropout > 0 and rng.random() < modality_dropout
            if hide and m != "visual":  # visual always stays: it exists for every video
                continue
            features[m][i, :n], masks[m][i, :n] = arrays[m], present[m]
        padding[i, :n], target[i, :n] = False, r.target
    to = lambda d, dt=None: {k: torch.from_numpy(v).to(device) for k, v in d.items()}  # noqa: E731
    return to(features), to(masks), torch.from_numpy(padding).to(device), torch.from_numpy(target).to(device)


def git_commit() -> str | None:
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                             timeout=10, cwd=Path(__file__).parent)
        return out.stdout.strip() or None if out.returncode == 0 else None
    except (OSError, subprocess.SubprocessError):
        return None


def train(cfg: TrainConfig, records: list[VideoRecord], signature: dict, log=print) -> dict:
    """Train on the fold's training videos, pick the best epoch on its validation videos,
    evaluate that checkpoint on the test videos. Returns the saved run summary."""
    from app.core.config import get_settings

    for r in records:
        if r.features.signature != signature:
            raise ValueError(
                f"{r.video_id}: features were extracted with different settings than the "
                "current configuration. Prepare the dataset again (ENV-CONTRACT.md, section H).")
    out = Path(cfg.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)

    splits = make_splits([r.video_id for r in records], cfg.n_folds, cfg.seed)
    split = splits[cfg.fold]
    (out / "splits.json").write_text(json.dumps(splits, indent=2), encoding="utf-8")
    by_id = {r.video_id: r for r in records}
    train_set, val_set, test_set = ([by_id[v] for v in split[k]] for k in ("train", "val", "test"))
    norm = checkpoint.fit_normalizer([r.features for r in train_set])  # training videos only

    device = "cuda" if cfg.device == "cuda" or (cfg.device == "auto" and torch.cuda.is_available()) else "cpu"
    first = records[0].features
    model_cfg = ModelConfig(first.visual.shape[1], first.audio.shape[1], first.text.shape[1],
                            cfg.hidden, cfg.layers, cfg.heads, cfg.dropout)
    model = TemporalFusionModel(model_cfg).to(device)
    optimiser = torch.optim.AdamW(model.parameters(), cfg.learning_rate, weight_decay=cfg.weight_decay)
    loss_fn = nn.BCEWithLogitsLoss(reduction="none")
    min_seconds = get_settings().highlight_min_seconds
    history, best_f, best_state, stale = [], -1.0, None, 0

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        order = rng.permutation(len(train_set))
        total = count = 0.0
        for start in range(0, len(order), cfg.batch_size):
            batch = [train_set[i] for i in order[start: start + cfg.batch_size]]
            feats, masks, padding, target = collate(batch, norm, device, cfg.modality_dropout, rng)
            loss = loss_fn(model(feats, masks, padding), target)
            loss = (loss * (~padding)).sum() / (~padding).sum()
            optimiser.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimiser.step()
            total, count = total + loss.item() * len(batch), count + len(batch)
        loaded = checkpoint.LoadedModel(_snapshot(model, model_cfg, norm), device)
        val = evaluate.evaluate_records(val_set, evaluate.model_scorer(loaded), cfg.budget_ratio, min_seconds)
        history.append({"epoch": epoch, "train_loss": total / count, "val_f_score": val["f_score_mean"]})
        log(f"epoch {epoch:3d}  loss {total / count:.4f}  val F-score {val['f_score_mean']:.4f}")
        if val["f_score_mean"] > best_f:
            best_f, best_state, stale = val["f_score_mean"], copy.deepcopy(model.state_dict()), 0
        else:
            stale += 1
            if stale >= cfg.patience:
                log("early stop: validation F-score stopped improving")
                break

    model.load_state_dict(best_state)
    loaded = checkpoint.LoadedModel(_snapshot(model, model_cfg, norm), device)
    evaluation = {
        "subset": "test", "fold": cfg.fold, "n_train": len(train_set), "n_val": len(val_set),
        "model": evaluate.evaluate_records(test_set, evaluate.model_scorer(loaded), cfg.budget_ratio, min_seconds),
        "heuristic_baseline": evaluate.evaluate_records(test_set, evaluate.heuristic_scorer, cfg.budget_ratio, min_seconds),
        "random_baseline": evaluate.evaluate_records(test_set, evaluate.random_scorer(cfg.seed), cfg.budget_ratio, min_seconds),
        "best_val_f_score": best_f,
    }
    training = {"config": asdict(cfg), "history": history}
    checkpoint.save_checkpoint(out / "vidfuse.pt", model.cpu(), norm, signature, training,
                               evaluation, split, git_commit())
    (out / "results.json").write_text(json.dumps({"training": training, "evaluation": evaluation},
                                                 indent=2), encoding="utf-8")
    return {"output_dir": str(out), "evaluation": evaluation}


def _cross_validate(cfg: TrainConfig, records, signature: dict) -> int:
    """Every fold in turn (each video is tested exactly once). Reports the mean over folds."""
    out, folds = Path(cfg.output_dir), []
    for k in range(cfg.n_folds):
        fold_cfg = TrainConfig(**{**asdict(cfg), "fold": k, "output_dir": str(out / f"fold{k}")})
        folds.append(train(fold_cfg, records, signature)["evaluation"])
    summary = {"config": asdict(cfg), "n_folds": cfg.n_folds}
    for name in ("model", "heuristic_baseline", "random_baseline"):
        summary[name] = {key: float(np.mean([f[name][key] for f in folds]))
                         for key in ("f_score_mean", "precision_mean", "recall_mean",
                                     "temporal_coverage_mean")}
    (out / "cv_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ("model", "heuristic_baseline", "random_baseline")},
                     indent=2))
    return 0


def _snapshot(model: TemporalFusionModel, cfg: ModelConfig, norm: checkpoint.Normalizer) -> dict:
    """An in-memory checkpoint, so validation uses exactly the code path inference uses."""
    return {
        "state_dict": copy.deepcopy(model.state_dict()), "model_config": cfg.to_dict(),
        "normalizer": {"audio_mean": norm.audio_mean.tolist(), "audio_std": norm.audio_std.tolist()},
        "signature": {}, "training": {}, "evaluation": None, "split": {}, "code_commit": None,
    }


def main(argv: list[str] | None = None) -> int:
    from app.core.config import get_settings
    from app.ml import features

    parser = argparse.ArgumentParser(description="Train the temporal fusion model.")
    parser.add_argument("--all-folds", action="store_true",
                        help="train and test every fold; writes cv_summary.json in --output-dir")
    parser.add_argument("--config", type=Path, help="JSON file with any TrainConfig fields")
    defaults = TrainConfig()
    for f in fields(TrainConfig):
        parser.add_argument(f"--{f.name.replace('_', '-')}", type=type(getattr(defaults, f.name)))
    args = parser.parse_args(argv)
    values = asdict(defaults)
    if args.config:
        values.update(json.loads(args.config.read_text(encoding="utf-8")))
    values.update({k: v for k, v in vars(args).items()
                   if k not in ("config", "all_folds") and v is not None})
    cfg = TrainConfig(**values)
    if not cfg.features_dir or not cfg.output_dir:
        parser.error("--features-dir and --output-dir are required")
    if cfg.dataset not in ("tvsum", "summe"):
        parser.error("--dataset must be tvsum or summe")
    signature = features.signature(get_settings(), features.library_versions())
    records = load_records(Path(cfg.features_dir), cfg.dataset)
    try:
        if args.all_folds:
            return _cross_validate(cfg, records, signature)
        summary = train(cfg, records, signature)
    except ValueError as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 2
    print(json.dumps({k: summary["evaluation"][k]["f_score_mean"] for k in
                      ("model", "heuristic_baseline", "random_baseline")}, indent=2))
    print(f"Saved to {summary['output_dir']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
