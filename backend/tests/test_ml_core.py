"""Time grid, scoring, selection, summary, fusion model and checkpoints."""

import itertools

import numpy as np
import pytest

from app.ml import scoring, selection, summary
from app.ml.features import FeatureSet, speech_coverage
from app.ml.grid import aggregate_mean, bin_count, overlap_matrix, resample_to_grid, time_to_bin


# ---------- time grid ----------

def test_bins_follow_known_timestamps():
    assert bin_count(6.0, 1.0) == 6 and bin_count(6.2, 1.0) == 7 and bin_count(0.3, 1.0) == 1
    assert [time_to_bin(t, 1.0) for t in (0, 0.4, 0.9996, 1.0, 5.2)] == [0, 0, 1, 1, 5]
    assert time_to_bin(2.4, 0.5) == 4


def test_aggregate_mean_averages_per_bin_and_masks_empty_bins():
    times = np.array([0.1, 0.6, 2.2, 2.4])
    values = np.array([[1.0], [3.0], [10.0], [20.0]])
    out, mask = aggregate_mean(times, values, 1.0, 4)
    assert mask.tolist() == [True, False, True, False]
    assert out[0, 0] == 2.0 and out[2, 0] == 15.0
    assert out[1, 0] == 0 and out[3, 0] == 0  # masked rows are zeros, only used with the mask


def test_aggregate_mean_ignores_times_outside_the_grid():
    out, mask = aggregate_mean(np.array([-3.0, 0.5, 99.0]), np.array([[9.0], [1.0], [9.0]]), 1.0, 2)
    assert mask.tolist() == [True, False] and out[0, 0] == 1.0


def test_overlap_matrix_gives_seconds_inside_each_bin():
    m = overlap_matrix([(0.5, 2.5), (3.0, 3.0)], 1.0, 4)
    assert m[:, 0].tolist() == [0.5, 1.0, 0.5, 0.0] and m[:, 1].sum() == 0


def test_speech_coverage_is_a_fraction_of_each_bin():
    cover = speech_coverage([{"start": 0.5, "end": 2.0, "text": "x"}], 1.0, 4)
    assert cover.tolist() == [0.5, 1.0, 0.0, 0.0]
    assert speech_coverage([], 1.0, 3).tolist() == [0, 0, 0]


def test_resample_to_grid_spreads_scores_over_the_duration():
    out = resample_to_grid(np.array([1.0, 1.0, 5.0, 5.0]), 8.0, 2.0)
    assert out.tolist() == [1.0, 1.0, 5.0, 5.0]
    sparse = resample_to_grid(np.array([2.0, 4.0]), 6.0, 1.0)
    assert len(sparse) == 6 and sparse[0] == 2.0 and sparse[-1] == 4.0


# ---------- heuristic scoring ----------

def feature_set(n=20, loud=range(12, 16), unusual=range(12, 16), speech=True):
    rng = np.random.default_rng(1)
    base = rng.normal(size=8)
    visual = np.tile(base, (n, 1)) + rng.normal(scale=0.05, size=(n, 8))
    for i in unusual:
        visual[i] = rng.normal(size=8) * 2
    visual /= np.linalg.norm(visual, axis=1, keepdims=True)
    audio = rng.normal(scale=0.1, size=(n, 5))
    audio[:, 0] = -50 + rng.normal(scale=0.2, size=n)
    for i in loud:
        audio[i, 0], audio[i, 1] = -10, 5
    text = np.zeros((n, 4), np.float32)
    tmask = np.zeros(n, bool)
    if speech:
        text[:, 0] = 1
        tmask[:] = True
    return FeatureSet(1.0, visual.astype(np.float32), np.ones(n, bool), audio.astype(np.float32),
                      np.ones(n, bool), text, tmask, {})


def test_heuristic_finds_the_loud_and_unusual_moment():
    fs = feature_set()
    result = scoring.heuristic_scores(fs, np.ones(fs.n_bins))
    assert result.method == "heuristic" and result.scores.min() >= 0 and result.scores.max() <= 1
    assert int(np.argmax(result.scores)) in range(11, 17)
    assert "No trained model" in result.note


def test_missing_modalities_are_left_out_not_zero_filled():
    fs = feature_set(speech=False)
    fs.audio_mask[:] = False
    result = scoring.heuristic_scores(fs, np.zeros(fs.n_bins))
    assert set(result.components) <= {"visual_representativeness", "visual_change"}
    assert np.isfinite(result.scores).all()
    only_text = feature_set()
    only_text.visual_mask[:] = False
    only_text.audio_mask[:] = False
    assert set(scoring.heuristic_scores(only_text, np.ones(20)).components) <= {
        "speech_activity", "text_centrality"}


def test_a_constant_signal_carries_no_information():
    fs = feature_set()
    fs.audio[:, 0] = -30.0  # same loudness everywhere
    parts = scoring.heuristic_components(fs, np.zeros(fs.n_bins))
    assert "audio_energy" not in parts


def test_explanations_name_the_signals_behind_a_moment():
    fs = feature_set()
    result = scoring.heuristic_scores(fs, np.ones(fs.n_bins))
    reasons = scoring.explain(result, 12, 15)
    assert reasons and all(0 <= r["value"] <= 1 and r["label"] for r in reasons)
    assert {r["signal"] for r in reasons} & {"audio_energy", "audio_events", "visual_change"}
    assert abs(sum(r["value"] for r in reasons) - 1.0) < 0.05 or len(reasons) == 3


# ---------- selection ----------

def test_segments_cover_every_bin_exactly_once():
    segments = selection.build_segments([(0, 4), (4, 25), (25, 30)], 30, 1.0, 10.0, 2.0)
    covered = [b for a, z in segments for b in range(a, z + 1)]
    assert covered == list(range(30))
    assert all((z - a + 1) <= 20 for a, z in segments)


def test_a_long_scene_is_split_so_it_cannot_use_the_whole_budget():
    segments = selection.build_segments([(0, 100)], 100, 1.0, 10.0, 2.0)
    assert len(segments) >= 10


def test_knapsack_matches_brute_force():
    rng = np.random.default_rng(0)
    for _ in range(20):
        weights = [int(w) for w in rng.integers(1, 6, size=7)]
        values = [float(v) for v in rng.random(7)]
        capacity = int(rng.integers(3, 12))
        chosen = selection.knapsack(values, weights, capacity)
        best = max(sum(values[i] for i in combo)
                   for r in range(8) for combo in itertools.combinations(range(7), r)
                   if sum(weights[i] for i in combo) <= capacity)
        assert sum(weights[i] for i in chosen) <= capacity
        assert abs(sum(values[i] for i in chosen) - best) < 1e-9


def test_selected_clips_respect_the_budget_and_prefer_high_scores():
    scores = np.zeros(40)
    scores[12:16] = 1.0
    segments = [(i, i + 3) for i in range(0, 40, 4)]
    clips = selection.select_clips(scores, segments, 0.1, 2.0, 1.0)
    assert clips == [(12, 15)]
    assert sum(b - a + 1 for a, b in clips) <= 4


def test_adjacent_chosen_segments_become_one_clip():
    scores = np.zeros(20)
    scores[4:12] = 1.0
    clips = selection.select_clips(scores, [(i, i + 3) for i in range(0, 20, 4)], 0.5, 2.0, 1.0)
    assert clips == [(4, 11)]


def test_budget_smaller_than_any_segment_still_gives_a_clip():
    scores = np.arange(10, dtype=float)
    clips = selection.select_clips(scores, [(0, 9)], 0.1, 2.0, 1.0)
    assert clips == [(8, 9)]  # the best 2-second window, not nothing


def test_clip_times_never_pass_the_video_end():
    assert selection.clip_times([(8, 9)], 1.0, 9.4) == [(8.0, 9.4)]


def test_speech_alignment_snaps_boundaries_within_budget():
    clips = [(2, 3)]
    speech = [{"start": 1.2, "end": 4.8, "text": "A spoken sentence."}]

    aligned = selection.align_clips_to_speech(
        clips, speech, step=1.0, duration=10.0, max_total_seconds=6.0
    )

    assert selection.clip_times(aligned, 1.0, 10.0) == [(1.0, 5.0)]


def test_speech_alignment_reverts_when_expansion_exceeds_budget():
    clips = [(2, 3)]
    speech = [{"start": 1.2, "end": 4.8, "text": "A spoken sentence."}]

    aligned = selection.align_clips_to_speech(
        clips, speech, step=1.0, duration=10.0, max_total_seconds=3.9
    )

    assert aligned == clips


# ---------- summary ----------

def test_summary_uses_only_real_sentences_in_time_order():
    from ml_fakes import SPEECH, hash_embedding

    texts = [s["text"] for s in SPEECH] + ["Extra words about something else entirely, mostly fillers."] * 3
    emb = np.stack([hash_embedding(t) for t in texts])
    text, chosen = summary.extractive_summary(texts, emb, 3)
    assert len(chosen) == 3 and chosen == sorted(chosen)
    assert all(piece in " ".join(texts) for piece in text.split(". ") if piece)
    assert text == " ".join(texts[i] for i in chosen)


def test_a_short_transcript_is_shown_in_full_and_nothing_gives_no_summary():
    text, chosen = summary.extractive_summary(["Hello there.", "Goodbye."], np.eye(2), 5)
    assert text == "Hello there. Goodbye." and chosen == [0, 1]
    assert summary.extractive_summary([], np.zeros((0, 2)), 3) == (None, [])
    assert summary.extractive_summary(["  "], np.eye(1), 3) == (None, [])


# ---------- fusion model and checkpoints ----------

torch = pytest.importorskip("torch")


def small_model():
    from app.ml.model import ModelConfig, TemporalFusionModel

    torch.manual_seed(0)
    return TemporalFusionModel(ModelConfig(8, 5, 4, hidden=16, layers=1, heads=2, dropout=0.0)).eval()


def batch(n=10, seed=0):
    g = torch.Generator().manual_seed(seed)
    feats = {"visual": torch.randn(2, n, 8, generator=g), "audio": torch.randn(2, n, 5, generator=g),
             "text": torch.randn(2, n, 4, generator=g)}
    masks = {k: torch.ones(2, n, dtype=torch.bool) for k in feats}
    return feats, masks, torch.zeros(2, n, dtype=torch.bool)


def test_model_output_has_one_logit_per_bin():
    feats, masks, padding = batch()
    assert small_model()(feats, masks, padding).shape == (2, 10)


def test_masked_values_cannot_influence_the_output():
    model = small_model()
    feats, masks, padding = batch()
    masks["text"][:, 3:7] = False
    masks["audio"][:] = False
    with torch.no_grad():
        before = model(feats, masks, padding)
        feats["text"][:, 3:7] = 1e3  # garbage under the mask
        feats["audio"] = feats["audio"] * 0 + 7.0
        after = model(feats, masks, padding)
    assert torch.allclose(before, after, atol=1e-6)


def test_padding_does_not_change_scores_of_real_bins():
    model = small_model()
    feats, masks, padding = batch(10)
    with torch.no_grad():
        short = model(feats, masks, padding)
        long_feats = {k: torch.cat([v, torch.randn(2, 4, v.shape[2])], 1) for k, v in feats.items()}
        long_masks = {k: torch.cat([v, torch.ones(2, 4, dtype=torch.bool)], 1) for k, v in masks.items()}
        long_pad = torch.cat([padding, torch.ones(2, 4, dtype=torch.bool)], 1)
        long = model(long_feats, long_masks, long_pad)[:, :10]
    assert torch.allclose(short, long, atol=1e-5)


def signature():
    return {"format": 1, "grid_seconds": 1.0, "frame_max_width": 640, "clip_model": "ViT-B-32",
            "clip_pretrained": "p", "text_model": "t", "audio_features": ["a"],
            "audio_sample_rate": 16000, "audio_hop_length": 512, "versions": {"x": "1"}}


def test_checkpoint_round_trip_and_extractor_mismatch(tmp_path):
    from app.ml import checkpoint

    model, norm = small_model(), checkpoint.Normalizer(np.zeros(5, np.float32), np.ones(5, np.float32))
    path = tmp_path / "c.pt"
    checkpoint.save_checkpoint(path, model, norm, signature(), {"config": {"seed": 1}},
                               {"model": {"f_score_mean": 0.5}}, {"fold": 0}, "abc123")
    loaded = checkpoint.load_checkpoint(path, signature(), "cpu")
    assert loaded.info["code_commit"] == "abc123" and loaded.info["evaluation"]["model"]["f_score_mean"] == 0.5

    fs = feature_set()
    fs = FeatureSet(1.0, np.pad(fs.visual, ((0, 0), (0, 0))), fs.visual_mask, fs.audio, fs.audio_mask,
                    fs.text, fs.text_mask, signature())
    a = checkpoint.predict_scores(loaded, fs)
    b = checkpoint.predict_scores(loaded, fs)
    assert a.shape == (20,) and ((a >= 0) & (a <= 1)).all() and np.allclose(a, b)

    other = {**signature(), "clip_model": "ViT-L-14"}
    with pytest.raises(checkpoint.CheckpointError, match="clip_model"):
        checkpoint.load_checkpoint(path, other, "cpu")
    with pytest.raises(checkpoint.CheckpointError, match="versions"):
        checkpoint.load_checkpoint(path, {**signature(), "versions": {"x": "2"}}, "cpu")


def test_unreadable_checkpoint_is_an_error_not_a_crash(tmp_path):
    from app.ml import checkpoint

    bad = tmp_path / "bad.pt"
    bad.write_bytes(b"not a checkpoint")
    with pytest.raises(checkpoint.CheckpointError):
        checkpoint.load_checkpoint(bad, signature(), "cpu")


@pytest.mark.filterwarnings("ignore:Detected pickle protocol")
def test_checkpoint_loading_refuses_pickled_code(tmp_path):
    import pickle

    from app.ml import checkpoint

    class Evil:
        def __reduce__(self):
            return (open, (str(tmp_path / "pwned"), "w"))

    path = tmp_path / "evil.pt"
    path.write_bytes(pickle.dumps(Evil()))
    with pytest.raises(checkpoint.CheckpointError):
        checkpoint.load_checkpoint(path, signature(), "cpu")
    assert not (tmp_path / "pwned").exists()


def test_model_scores_explain_by_masking_a_modality(tmp_path):
    from app.ml import checkpoint

    model, norm = small_model(), checkpoint.Normalizer(np.zeros(5, np.float32), np.ones(5, np.float32))
    path = tmp_path / "c.pt"
    checkpoint.save_checkpoint(path, model, norm, signature(), {}, None, {}, None)
    loaded = checkpoint.load_checkpoint(path, signature(), "cpu")
    fs = feature_set()
    fs = FeatureSet(1.0, fs.visual, fs.visual_mask, fs.audio, fs.audio_mask, fs.text, fs.text_mask, {})
    result = scoring.model_scores(fs, loaded.predictor())
    assert result.method == "model" and set(result.components) == {"visual", "audio", "text"}
    assert all(np.nanmin(v) >= 0 for v in result.components.values())
    fs.text_mask[:] = False
    assert "text" not in scoring.model_scores(fs, loaded.predictor()).components
