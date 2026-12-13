"""Dataset loaders, splits, evaluation metrics and the training workflow.

The annotation files here are small synthetic files in the documented SumMe/TVSum formats.
They test the code, NOT the quality of any model: no real dataset is used or bundled."""

import json

import numpy as np
import pytest

pytest.importorskip("torch")

from app.core.config import get_settings  # noqa: E402
from app.ml import checkpoint, datasets, evaluate, features, prepare_dataset, train  # noqa: E402
from app.ml.datasets import VideoRecord  # noqa: E402
from app.ml.features import FeatureSet  # noqa: E402
from ml_fakes import FakeModels  # noqa: E402
from media_samples import varied_clip  # noqa: E402

SIGNATURE = {"format": 1, "grid_seconds": 1.0, "test": True}


def record(name, dataset="tvsum", n=24, seed=0, signature=None):
    """Synthetic video whose importance really is a function of its features."""
    rng = np.random.default_rng(seed)
    importance = np.zeros(n)
    start = int(rng.integers(1, max(n - 7, 2)))
    importance[start: start + 6] = 1.0
    visual = rng.normal(size=(n, 8)).astype(np.float32)
    visual[:, 0] += 3 * importance
    audio = rng.normal(size=(n, 5)).astype(np.float32)
    audio[:, 0] += 2 * importance
    text = np.zeros((n, 4), np.float32)
    tmask = np.zeros(n, bool)
    fs = FeatureSet(1.0, visual, np.ones(n, bool), audio, np.ones(n, bool), text, tmask,
                    signature or SIGNATURE)
    users = np.clip(importance + rng.normal(scale=0.1, size=(3, n)), 0, 1)
    segments = [(i, min(i + 3, n - 1)) for i in range(0, n, 4)]
    refs = evaluate.reference_summaries(users, segments, 0.25, 2.0, 1.0)
    return VideoRecord(name, dataset, fs, importance, users, refs, segments, np.zeros(n))


# ---------- annotation loaders ----------

def test_tvsum_annotations_are_grouped_per_video(tmp_path):
    tsv = tmp_path / "anno.tsv"
    tsv.write_text("vidA\tBT\t1,2,3\nvidA\tBT\t3,2,1\nvidB\tVT\t5,5\n\nbad\n", encoding="utf-8")
    parsed = datasets.load_tvsum_annotations(tsv)
    assert parsed == {"vidA": [[1, 2, 3], [3, 2, 1]], "vidB": [[5, 5]]}


def test_summe_annotations_are_read_from_mat_files(tmp_path):
    from scipy.io import savemat

    frames = np.zeros((50, 3))
    frames[10:20, 0] = 1
    savemat(tmp_path / "Air_Force_One.mat", {"user_score": frames, "nFrames": 50})
    savemat(tmp_path / "Broken.mat", {"other": 1})
    with pytest.raises(ValueError, match="Broken"):
        datasets.load_summe_annotations(tmp_path)
    (tmp_path / "Broken.mat").unlink()
    parsed = datasets.load_summe_annotations(tmp_path)
    assert parsed["Air_Force_One"].shape == (3, 50)


def test_labels_land_on_the_grid_and_are_normalised():
    users, target = datasets.tvsum_labels([[1, 1, 5, 5], [2, 2, 4, 6]], 8.0, 2.0)
    assert users.shape == (2, 4) and target.min() == 0 and target.max() == 1
    assert target[2] > target[0]
    frames = np.zeros((2, 100))
    frames[0, 50:] = 1
    users, target = datasets.summe_labels(frames, 10.0, 1.0)
    assert users.shape == (2, 10) and users[0, 7] == 1 and users[0, 2] == 0


# ---------- splits: no leakage ----------

def test_splits_put_every_video_in_exactly_one_set():
    ids = [f"v{i}" for i in range(23)]
    splits = datasets.make_splits(ids, 5, seed=1)
    assert len(splits) == 5
    for s in splits:
        sets = [set(s["train"]), set(s["val"]), set(s["test"])]
        assert sum(map(len, sets)) == 23 and set.union(*sets) == set(ids)
        assert not (sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2])
    assert sorted(v for s in splits for v in s["test"]) == sorted(ids)  # each tested once
    assert datasets.make_splits(ids, 5, seed=1) == splits  # reproducible
    assert datasets.make_splits(ids, 5, seed=2) != splits
    with pytest.raises(ValueError):
        datasets.make_splits(["a", "b"], 5, 0)


# ---------- metrics ----------

def test_f_score_on_known_values():
    pred = np.array([1, 1, 0, 0, 1, 0], bool)
    ref = np.array([1, 0, 0, 0, 1, 1], bool)
    assert evaluate.f_score(pred, ref) == pytest.approx(2 / 3)  # P = R = 2/3
    assert evaluate.f_score(pred, ~pred) == 0.0
    assert evaluate.f_score(pred, pred) == 1.0


def test_tvsum_averages_over_annotators_and_summe_takes_the_best():
    rec = record("a")
    perfect = rec.target.copy()
    tv = evaluate.evaluate_record(perfect, rec, 0.25, 2.0)
    mine = evaluate.summary_mask(perfect, rec.segments, 0.25, 2.0, 1.0)
    manual = np.mean([evaluate.f_score(mine, ref) for ref in rec.user_summaries])
    assert tv["f_score"] == pytest.approx(manual) and tv["kendall_tau"] > 0.3

    summe = record("b", dataset="summe")
    summe.user_summaries = np.stack([summe.user_summaries[0], ~summe.user_summaries[0]])
    out = evaluate.evaluate_record(summe.target, summe, 0.25, 2.0)
    assert out["f_score"] >= evaluate.f_score(
        evaluate.summary_mask(summe.target, summe.segments, 0.25, 2.0, 1.0), ~summe.user_summaries[0])
    assert "kendall_tau" not in out  # TVSum protocol only


def test_good_scores_beat_random_scores():
    records = [record(f"v{i}", seed=i) for i in range(10)]
    good = evaluate.evaluate_records(records, lambda r: r.target, 0.25, 2.0)
    rand = evaluate.evaluate_records(records, evaluate.random_scorer(0), 0.25, 2.0)
    assert good["f_score_mean"] > rand["f_score_mean"] + 0.2


def test_datasets_are_never_mixed_in_one_evaluation():
    with pytest.raises(ValueError, match="one dataset"):
        evaluate.evaluate_records([record("a"), record("b", dataset="summe")], lambda r: r.target, 0.25, 2.0)


def test_records_round_trip_through_files(tmp_path):
    rec = record("clip1")
    datasets.save_record(tmp_path / "clip1.npz", rec)
    back = datasets.load_record(tmp_path / "clip1.npz")
    assert back.video_id == "clip1" and back.dataset == "tvsum"
    assert np.array_equal(back.features.visual, rec.features.visual)
    assert back.segments == rec.segments and back.user_summaries.dtype == bool
    with pytest.raises(FileNotFoundError):
        datasets.load_records(tmp_path, "summe")


# ---------- training ----------

def test_training_learns_saves_a_checkpoint_and_reports_real_metrics(tmp_path):
    records = [record(f"v{i}", seed=i) for i in range(15)]
    cfg = train.TrainConfig(dataset="tvsum", output_dir=str(tmp_path / "run"), epochs=12,
                            hidden=16, layers=1, heads=2, batch_size=4, learning_rate=3e-3,
                            budget_ratio=0.25, device="cpu", patience=50)
    log = []
    summary = train.train(cfg, records, SIGNATURE, log=log.append)
    out = tmp_path / "run"

    history = json.loads((out / "results.json").read_text())["training"]["history"]
    assert len(history) == 12 and history[-1]["train_loss"] < history[0]["train_loss"]
    assert (out / "vidfuse.pt").is_file() and (out / "splits.json").is_file()
    ev = summary["evaluation"]
    assert ev["subset"] == "test" and ev["model"]["n_videos"] == len(json.loads((out / "splits.json").read_text())[0]["test"])
    assert 0 <= ev["model"]["f_score_mean"] <= 1
    assert set(ev) >= {"heuristic_baseline", "random_baseline", "best_val_f_score"}

    loaded = checkpoint.load_checkpoint(out / "vidfuse.pt", SIGNATURE, "cpu")
    assert loaded.info["training"]["config"]["seed"] == 12345
    assert loaded.info["evaluation"]["model"]["f_score_mean"] == ev["model"]["f_score_mean"]
    assert loaded.info["split"]["fold"] == 0
    # the normaliser was computed from training videos only
    splits = json.loads((out / "splits.json").read_text())[0]
    by_id = {r.video_id: r for r in records}
    expect = checkpoint.fit_normalizer([by_id[v].features for v in splits["train"]])
    assert np.allclose(loaded.normalizer.audio_mean, expect.audio_mean, atol=1e-5)


def test_training_is_reproducible_from_its_seed(tmp_path):
    records = [record(f"v{i}", seed=i) for i in range(10)]
    results = []
    for name in ("a", "b"):
        cfg = train.TrainConfig(output_dir=str(tmp_path / name), epochs=3, hidden=16, layers=1,
                                heads=2, device="cpu", seed=7, budget_ratio=0.25)
        train.train(cfg, records, SIGNATURE, log=lambda _m: None)
        results.append(json.loads((tmp_path / name / "results.json").read_text())["training"]["history"])
    assert results[0] == results[1]


def test_training_refuses_features_from_different_extractors(tmp_path):
    records = [record(f"v{i}", seed=i, signature={**SIGNATURE, "clip_model": "other"}) for i in range(8)]
    with pytest.raises(ValueError, match="different settings"):
        train.train(train.TrainConfig(output_dir=str(tmp_path / "r"), device="cpu"), records,
                    SIGNATURE, log=lambda _m: None)


def test_batches_mask_missing_and_padded_bins_instead_of_inventing_data():
    a, b = record("a", n=10), record("b", n=14)
    norm = checkpoint.fit_normalizer([a.features, b.features])
    feats, masks, padding, target = train.collate([a, b], norm, "cpu")
    assert feats["visual"].shape == (2, 14, 8) and padding[0, 10:].all() and not padding[1].any()
    assert not masks["text"].any()  # these videos have no speech
    assert not masks["visual"][0, 10:].any()  # padding is masked too
    _, dropped, _, _ = train.collate([a, b], norm, "cpu", modality_dropout=1.0,
                                     rng=np.random.default_rng(0))
    assert not dropped["audio"].any() and dropped["visual"][0, :10].all()  # visual always stays


def test_cli_trains_from_prepared_files(tmp_path, capsys):
    features_dir = tmp_path / "features"
    features_dir.mkdir()
    sig = features.signature(get_settings(), features.library_versions())
    for i in range(8):
        datasets.save_record(features_dir / f"v{i}.npz", record(f"v{i}", seed=i, signature=sig))
    code = train.main(["--dataset", "tvsum", "--features-dir", str(features_dir),
                       "--output-dir", str(tmp_path / "run"), "--epochs", "2", "--hidden", "16",
                       "--layers", "1", "--heads", "2", "--device", "cpu", "--n-folds", "4"])
    assert code == 0 and (tmp_path / "run" / "vidfuse.pt").is_file()
    assert "Saved to" in capsys.readouterr().out
    code = evaluate.main(["--checkpoint", str(tmp_path / "run" / "vidfuse.pt"),
                          "--features-dir", str(features_dir), "--dataset", "tvsum",
                          "--split-file", str(tmp_path / "run" / "splits.json"),
                          "--output", str(tmp_path / "eval.json")])
    assert code == 0 and json.loads((tmp_path / "eval.json").read_text())["subset"] == "test"
    assert "random_baseline" in capsys.readouterr().out


def test_evaluate_cli_rejects_a_checkpoint_from_other_extractors(tmp_path, capsys):
    features_dir = tmp_path / "f"
    features_dir.mkdir()
    datasets.save_record(features_dir / "v.npz", record("v"))
    train.train(train.TrainConfig(output_dir=str(tmp_path / "r"), epochs=1, hidden=16, layers=1,
                                  heads=2, device="cpu", n_folds=3),
                [record(f"v{i}", seed=i) for i in range(6)], SIGNATURE, log=lambda _m: None)
    code = evaluate.main(["--checkpoint", str(tmp_path / "r" / "vidfuse.pt"),
                          "--features-dir", str(features_dir), "--dataset", "tvsum"])
    assert code == 2 and "different feature extractors" in capsys.readouterr().err


# ---------- dataset preparation from real video files ----------

def test_prepare_dataset_extracts_features_and_labels_from_a_video(tmp_path, data_dir):
    from app.media import ffmpeg

    video = varied_clip(tmp_path / "clipA.mp4")
    settings = get_settings()
    tools = ffmpeg.find_tools(None)
    out = tmp_path / "clipA.npz"
    prepare_dataset.prepare_video(
        dataset="tvsum", name="clipA", video=video, annotation=[[1, 2, 3, 5, 5, 2], [1, 1, 4, 5, 2, 1]],
        settings=settings, tools=tools, device="cpu", out_file=out, transcribe=True, models=FakeModels())
    rec = datasets.load_record(out)
    assert rec.dataset == "tvsum" and rec.features.n_bins == 12
    assert rec.user_scores.shape == (2, 12) and rec.user_summaries.shape == (2, 12)
    assert rec.features.visual_mask.all() and rec.features.audio_mask.all()
    assert rec.features.text_mask.any() and rec.speech_coverage.max() > 0.5
    covered = [b for a, z in rec.segments for b in range(a, z + 1)]
    assert covered == list(range(12))

    summe = tmp_path / "clipB.npz"
    frames = np.zeros((2, 120))
    frames[0, 40:80] = 1
    prepare_dataset.prepare_video(
        dataset="summe", name="clipB", video=video, annotation=frames, settings=settings,
        tools=tools, device="cpu", out_file=summe, transcribe=False, models=FakeModels())
    rec = datasets.load_record(summe)
    assert rec.dataset == "summe" and not rec.features.text_mask.any()  # --no-speech: masked
    assert rec.user_summaries[0].sum() > 0


def test_prepare_cli_skips_missing_and_unsupported_videos(tmp_path, capsys, monkeypatch):
    root = tmp_path / "tv"
    (root / "video").mkdir(parents=True)
    (root / "ydata-tvsum50-anno.tsv").write_text("vid1\tBT\t1,2,3\n", encoding="utf-8")
    (root / "video" / "vid1.avi").write_bytes(b"x")  # not an accepted container
    code = prepare_dataset.main(["--dataset", "tvsum", "--root", str(root),
                                 "--output-dir", str(tmp_path / "out")])
    assert code == 1 and "SKIP vid1" in capsys.readouterr().err
