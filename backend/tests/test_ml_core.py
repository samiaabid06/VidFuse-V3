"""Time grid, scoring, selection, summary, fusion model and checkpoints."""

import itertools

import numpy as np
import pytest

from app.ml import scoring, selection, summary
from app.ml.features import AUDIO_FEATURES, FeatureSet, speech_coverage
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


# ---------- summary and highlight of spoken videos ----------

# A synthetic short talk: introduction, background, then the plan, in lines as Whisper cuts them.
TALK = [
    (4, 8, "Hello and welcome to the first session of Botany 210."),
    (8, 10, "It is a new room."),
    (10, 12, "My name is Priya Raman."),
    (12, 15, "I have worked in the plant laboratory"),
    (15, 18, "for almost twelve years,"),
    (18, 21, "and I have taught the field course since 2015."),
    (21, 26, "This year we are offering the complete two semester version of the course."),
    (26, 27, "Okay."),
    (27, 31, "Today we will go through the grading policy"),
    (31, 35, "and after that we will begin with how roots absorb water."),
]


def talk(lines=TALK):
    from ml_fakes import hash_embedding

    segments = [{"start": float(a), "end": float(b), "text": t} for a, b, t in lines]
    sentences = summary.build_sentences(segments)
    vectors = summary.sentence_embeddings(
        sentences, np.stack([hash_embedding(s["text"]) for s in segments]))
    texts = [s["text"] for s in sentences]
    return sentences, vectors, texts, summary.content_scores(texts, vectors)


def spoken_moments(scores, lines=TALK, duration=36.0, budget=None):
    sentences, vectors, _texts, content = talk(lines)
    return selection.select_spoken_moments(
        np.asarray(scores, dtype=float), sentences, content, vectors,
        budget or 0.5 * duration, 2.0, 10.0, 1.0, duration)


def test_adjacent_lines_become_whole_sentences_with_their_own_times():
    sentences, _v, texts, _c = talk()
    assert "I have worked in the plant laboratory for almost twelve years, " \
           "and I have taught the field course since 2015." in texts
    assert len(texts) == 7 and all(t.endswith(".") for t in texts)
    assert (sentences[3]["start"], sentences[3]["end"]) == (12.0, 21.0)


def test_sentences_split_inside_a_line_but_not_at_titles_or_decimals():
    lines = [(0, 10, "Dr. Lee measured 3.5 grams. Then the"), (10, 14, "scale broke. Why? Nobody knows")]
    sentences, _v, texts, _c = talk(lines)
    assert texts == ["Dr. Lee measured 3.5 grams.", "Then the scale broke.", "Why?", "Nobody knows"]
    assert all(a["end"] <= b["start"] + 1e-9 for a, b in zip(sentences, sentences[1:]))
    assert sentences[0]["start"] == 0 and sentences[-1]["end"] == 14


def test_a_long_pause_or_endless_speech_still_ends_a_sentence():
    assert talk([(0, 2, "and so on"), (9, 11, "something else")])[2] == ["and so on", "something else"]
    endless = talk([(i, i + 1, "words without any punctuation at all here") for i in range(40)])[2]
    assert len(endless) > 1 and all(len(t.split()) <= 60 for t in endless)


def test_a_talk_summary_covers_introduction_background_and_plan():
    _s, vectors, texts, _c = talk()
    text, chosen = summary.extractive_summary(
        texts, vectors, summary.sentence_count(len(texts), 10))
    for part in ("Botany 210", "twelve years", "two semester version", "roots absorb water"):
        assert part in text
    assert "Okay." not in text
    assert chosen == sorted(chosen) and text == " ".join(texts[i] for i in chosen)


def test_repeated_sentences_appear_once():
    lines = [(i * 4, i * 4 + 4, t) for i, t in enumerate(
        ["Water the seedlings every morning before the sun is high."] * 6
        + ["Compost improves the soil structure over several seasons.",
           "Prune the oldest branches late in winter to encourage growth.",
           "Rotate the crops so that pests cannot settle in one bed."])]
    _s, vectors, texts, _c = talk(lines)
    for limit in (3, 4, 20):
        text, _chosen = summary.extractive_summary(texts, vectors, limit)
        assert text.count("Water the seedlings") <= 1
        assert "Compost" in text or "Prune" in text


def test_longer_transcripts_get_more_sentences_up_to_the_setting():
    counts = [summary.sentence_count(n, 10) for n in (1, 5, 15, 40, 400)]
    assert counts == sorted(counts) and counts[0] == 1 and counts[-1] == 10
    assert summary.sentence_count(400, 3) == 3


def test_spoken_moments_are_ordered_whole_sentences_within_budget_and_video():
    sentences = talk()[0]
    for seed in range(20):
        clips = spoken_moments(np.random.default_rng(seed).random(36))
        assert clips and sum(b - a for a, b in clips) <= 18 + 1e-6
        assert all(0 <= a < b <= 36 for a, b in clips)
        assert all(x[1] < y[0] for x, y in zip(clips, clips[1:]))
        for s in sentences:  # kept whole or left out, apart from the short lead-in and lead-out
            inside = sum(max(0, min(b, s["end"]) - max(a, s["start"])) for a, b in clips)
            assert inside < 0.31 or inside == pytest.approx(s["end"] - s["start"])


def test_spoken_moments_do_not_favour_the_ending():
    """The model rates the end highest, as it did for a real lecture; the start still counts."""
    clips = spoken_moments(np.linspace(0.2, 0.4, 36))
    assert clips[0][0] < 12 and clips[-1][1] > 20


def test_long_high_scoring_late_sentences_do_not_push_out_the_introduction():
    lines = [TALK[0], *[(12 + i * 8, 20 + i * 8, t) for i, t in enumerate([
        "Professor Raman has directed the Greenfield plant laboratory for almost twelve years.",
        "The Greenfield field course covers 14 habitats across three different mountain regions.",
        "Students measure 25 species, record the soil chemistry and compare every habitat."])]]
    scores = np.full(36, 0.15)
    scores[12:] = 0.4
    clips = spoken_moments(scores, lines, budget=21.0)
    assert clips[0][0] <= 4 and clips[0][1] >= 8 and clips[-1][1] >= 28


def test_the_model_scores_still_decide_between_equally_informative_sentences():
    lines = [(i * 6, i * 6 + 5, f"Plot number {i}{i} contains several unusual orchids.") for i in range(6)]
    for target in (0, 3, 5):
        scores = np.full(36, 0.1)
        scores[target * 6: target * 6 + 5] = 0.9
        [clip] = spoken_moments(scores, lines, budget=6.0)
        assert clip[0] <= target * 6 and clip[1] >= target * 6 + 5


def test_repeated_speech_is_not_selected_twice():
    same = "Remember to water every seedling before the morning sun arrives."
    lines = [(0, 5, same), (10, 15, same), (20, 25, same),
             (30, 35, "Compost gradually improves heavy clay soil structure.")]
    clips = spoken_moments(np.full(36, 0.5), lines, budget=11.5)
    assert any(a <= 30 and b >= 35 for a, b in clips)


def test_adjacent_sentences_are_joined_into_one_clip():
    lines = [(0, 4, TALK[0][2]), (4.5, 9, TALK[6][2]), (9.4, 14, TALK[9][2])]
    assert len(spoken_moments(np.full(16, 0.5), lines, duration=16.0, budget=16.0)) == 1


def test_a_fragment_that_cannot_be_extended_is_left_out():
    lines = [(0, 8, TALK[0][2]), (12, 20, TALK[6][2]), (28, 28.6, "Sure.")]
    clips = spoken_moments(np.full(36, 0.5), lines, budget=17.8)
    assert clips and all(b - a >= 2 for a, b in clips)
    [only] = spoken_moments(np.full(2, 0.5), [(0, 1.2, "Sure.")], duration=1.5, budget=1.5)
    assert only[0] == 0  # nothing else to show


def test_invalid_candidates_are_ignored():
    vectors = np.eye(4)
    bad = [{"start": 5.0, "end": 5.0}, {"start": -3.0, "end": 2.0}, {"start": 50.0, "end": 60.0},
           {"start": 9.0, "end": 4.0}]
    clips = selection.select_spoken_moments(
        np.full(20, 0.5), bad, np.ones(4), vectors, 8.0, 2.0, 5.0, 1.0, 20.0)
    assert clips and all(0 <= a < b <= 20 for a, b in clips)
    assert selection.select_spoken_moments(
        np.full(1, 0.5), [], np.ones(0), np.zeros((0, 4)), 1.0, 2.0, 5.0, 1.0, 1.0) == []


def test_a_sentence_longer_than_the_budget_still_gives_a_clip():
    [clip] = spoken_moments(np.full(30, 0.5), [(0, 30, TALK[0][2])], duration=30.0, budget=6.0)
    assert clip == (0.0, 6.0)


def test_speech_budget_follows_the_content_only_for_short_videos():
    budget = selection.speech_budget
    assert budget(52, 0.3, 2, 5) == pytest.approx(15.6)  # little to say: the plain share
    assert budget(52, 0.3, 2, 20) == 20  # more to say: as much as that takes
    assert budget(52, 0.3, 2, 50) == 26  # but never more than half
    assert budget(120, 0.3, 2, 100) == 45
    assert budget(900, 0.3, 2, 500) == 270  # long videos keep the configured share
    assert budget(1.5, 0.3, 2, 1) == 1.5


def test_short_units_fill_the_budget_of_a_one_shot_video():
    """52 one-second bins, one scene: 9-second units left 6 of the 15 budgeted seconds unused."""
    pieces = selection.build_segments([(0, 52)], 52, 1.0, min(10.0, 0.3 * 52 / 3), 2.0)
    clips = selection.select_clips(np.linspace(0, 1, 52), pieces, 0.3, 2.0, 1.0)
    assert 12 <= sum(b - a + 1 for a, b in clips) <= 15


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


def saved_model(tmp_path):
    from app.ml import checkpoint

    norm = checkpoint.Normalizer(np.zeros(5, np.float32), np.ones(5, np.float32))
    path = tmp_path / "c.pt"
    checkpoint.save_checkpoint(path, small_model(), norm, signature(), {}, None, {}, None)
    return checkpoint.load_checkpoint(path, signature(), "cpu")


@pytest.mark.parametrize("name", ["visual", "audio", "text"])
def test_features_of_the_wrong_size_are_an_error_not_a_missing_modality(tmp_path, name):
    from app.ml import checkpoint

    loaded, fs = saved_model(tmp_path), feature_set()
    if name == "audio":
        loaded.normalizer = checkpoint.Normalizer(np.zeros(6, np.float32), np.ones(6, np.float32))
    setattr(fs, name, np.pad(getattr(fs, name), ((0, 0), (0, 1))))
    with pytest.raises(checkpoint.CheckpointError, match=name):
        loaded.predictor()(fs)


def test_audio_feature_order_is_part_of_the_checkpoint_contract(tmp_path):
    from app.ml import checkpoint

    saved_model(tmp_path)
    reordered = signature()
    reordered["audio_features"] = list(reversed(AUDIO_FEATURES))
    with pytest.raises(checkpoint.CheckpointError, match="audio_features"):
        checkpoint.load_checkpoint(tmp_path / "c.pt", reordered, "cpu")


def test_model_scores_are_finite_and_one_per_bin(tmp_path):
    fs = feature_set()
    result = scoring.model_scores(fs, saved_model(tmp_path).predictor())
    assert result.scores.shape == (fs.n_bins,) and np.isfinite(result.scores).all()
    assert result.scores.min() >= 0 and result.scores.max() <= 1


def test_invalid_model_output_is_refused():
    for bad in (np.full(20, np.nan), np.zeros(19)):
        with pytest.raises(scoring.InvalidScoresError):
            scoring.model_scores(feature_set(), lambda _fs, drop=None, bad=bad: bad)


def test_a_modality_that_lowers_a_clip_overall_is_not_given_as_its_reason():
    def predictor(fs, drop=None):
        scores = np.full(fs.n_bins, 0.5)
        if drop == "audio":  # audio helps bin 0 a little and hurts bins 1 to 3 a lot
            scores[0], scores[1:4] = 0.3, 0.9
        if drop == "visual":
            scores -= 0.2
        return scores

    result = scoring.model_scores(feature_set(), predictor)
    assert [r["signal"] for r in scoring.explain(result, 0, 3)] == ["visual"]
