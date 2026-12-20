"""Cross-validation CLI, GPU clean-up and the new metrics (need PyTorch)."""

import json

import pytest

pytest.importorskip("torch")

from app.core.config import get_settings  # noqa: E402
from app.ml import datasets, devices, features, train  # noqa: E402
from test_training import record  # noqa: E402


def test_free_gpu_memory_is_safe_without_a_gpu():
    devices.free_gpu_memory()


def test_all_folds_cli_writes_a_cross_validation_summary(tmp_path, capsys):
    features_dir = tmp_path / "f"
    features_dir.mkdir()
    sig = features.signature(get_settings(), features.library_versions())
    for i in range(6):
        datasets.save_record(features_dir / f"v{i}.npz", record(f"v{i}", seed=i, signature=sig))
    code = train.main(["--dataset", "tvsum", "--features-dir", str(features_dir),
                       "--output-dir", str(tmp_path / "cv"), "--epochs", "2", "--hidden", "16",
                       "--layers", "1", "--heads", "2", "--device", "cpu", "--n-folds", "3",
                       "--all-folds"])
    assert code == 0
    summary = json.loads((tmp_path / "cv" / "cv_summary.json").read_text())
    assert summary["n_folds"] == 3
    for name in ("model", "heuristic_baseline", "random_baseline"):
        assert {"f_score_mean", "precision_mean", "recall_mean", "temporal_coverage_mean"} \
            <= set(summary[name])
    for k in range(3):
        result = json.loads((tmp_path / "cv" / f"fold{k}" / "results.json").read_text())
        per_video = result["evaluation"]["model"]["per_video"][0]
        assert 0 <= per_video["precision"] <= 1 and 0 <= per_video["temporal_coverage"] <= 1
