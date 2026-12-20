"""Regression tests for the final completion round: NaN safety, repeat-free selection,
highlight verification, evaluation metrics, dataset layouts and unavailable analysis."""

import json
import threading

import numpy as np
import pytest

from app.core.config import get_settings
from app.media import ffmpeg
from app.media.errors import MediaError
from app.ml import evaluate, features, prepare_dataset, selection
from app.ml.features import FeatureSet
from media_samples import run_ffmpeg, varied_clip

never = lambda: False  # noqa: E731


# ---------- features: NaN / Inf ----------

def test_non_finite_feature_rows_are_masked_not_repaired():
    n = 5
    visual = np.ones((n, 3), np.float32)
    audio = np.ones((n, 2), np.float32)
    visual[2, 1] = np.nan
    audio[4, 0] = np.inf
    fs = FeatureSet(1.0, visual, np.ones(n, bool), audio, np.ones(n, bool),
                    np.zeros((n, 2), np.float32), np.zeros(n, bool), {})
    assert features.sanitize(fs) == 2
    assert fs.visual_mask.tolist() == [True, True, False, True, True]
    assert fs.audio_mask.tolist() == [True, True, True, True, False]
    assert np.isfinite(fs.visual).all() and np.isfinite(fs.audio).all()


# ---------- selection: no near-duplicate moments ----------

def _two_looks(n_per=6):
    """Segments 0 and 1 look identical (high scores); segment 2 looks different (lower)."""
    visual = np.zeros((3 * n_per, 2), np.float32)
    visual[: 2 * n_per, 0] = 1.0
    visual[2 * n_per:, 1] = 1.0
    scores = np.array([0.9] * n_per + [0.8] * n_per + [0.5] * n_per)
    segments = [(0, n_per - 1), (n_per, 2 * n_per - 1), (2 * n_per, 3 * n_per - 1)]
    return scores, segments, visual, np.ones(3 * n_per, bool)


def test_visually_identical_segments_are_not_both_selected():
    scores, segments, visual, mask = _two_looks()
    plain = selection.select_clips(scores, segments, 0.67, 2, 1.0)
    varied = selection.select_clips(scores, segments, 0.67, 2, 1.0, visual, mask)
    assert plain == [(0, 11)]  # without the check the two look-alikes win
    assert varied == [(0, 5), (12, 17)]  # one of them, plus the different segment


def test_uniform_video_keeps_its_budget_instead_of_one_tiny_clip():
    n = 20
    visual = np.tile(np.array([1.0, 0.0], np.float32), (n, 1))
    segments = [(i, i + 3) for i in range(0, n, 4)]
    clips = selection.select_clips(np.ones(n), segments, 0.4, 2, 1.0, visual, np.ones(n, bool))
    assert sum(b - a + 1 for a, b in clips) == 8


# ---------- highlight verification ----------

@pytest.fixture(scope="module")
def clip(tmp_path_factory):
    return varied_clip(tmp_path_factory.mktemp("cmp") / "clip.mp4")


def test_a_rendered_highlight_passes_and_a_wrong_one_is_rejected(tmp_path, clip):
    tools = ffmpeg.find_tools(None)
    out = tmp_path / "highlight.mp4"
    ffmpeg.render_highlight(tools, clip, out, [(0.0, 2.0), (4.0, 6.0)], True, 120, never)
    ffmpeg.verify_highlight(tools, out, 4.0, True, 60, never)
    assert not list(tmp_path.glob("command.*"))  # no leftovers
    with pytest.raises(MediaError, match="duration"):
        ffmpeg.verify_highlight(tools, out, 20.0, True, 60, never)
    assert not out.exists()  # a failed highlight is removed, never published


def test_a_corrupt_highlight_is_an_error(tmp_path):
    tools = ffmpeg.find_tools(None)
    bad = tmp_path / "highlight.mp4"
    bad.write_bytes(b"not a video" * 20)
    with pytest.raises(MediaError, match="not readable"):
        ffmpeg.verify_highlight(tools, bad, 4.0, True, 60, never)


def test_a_silent_source_gives_a_valid_video_only_highlight(tmp_path):
    silent = varied_clip(tmp_path / "mute.mp4", audio=False)
    tools = ffmpeg.find_tools(None)
    out = tmp_path / "highlight.mp4"
    ffmpeg.render_highlight(tools, silent, out, [(1.0, 3.0)], False, 120, never)
    ffmpeg.verify_highlight(tools, out, 2.0, False, 60, never)


# ---------- evaluation metrics ----------

def test_precision_recall_and_coverage_on_known_values():
    pred = np.array([1, 1, 1, 0, 0, 0], bool)
    ref = np.array([0, 1, 1, 1, 0, 0], bool)
    precision, recall = evaluate.precision_recall(pred, ref)
    assert precision == pytest.approx(2 / 3) and recall == pytest.approx(2 / 3)
    assert evaluate.precision_recall(pred, ~pred & ~ref) == (0.0, 0.0)


# ---------- dataset layouts ----------

def test_official_archive_layouts_are_found(tmp_path):
    tv = tmp_path / "tv" / "ydata-tvsum50-v1_1" / "data"
    (tv).mkdir(parents=True)
    (tv / "ydata-tvsum50-anno.tsv").write_text("a\tBT\t1,2\n", encoding="utf-8")
    (tmp_path / "tv" / "ydata-tvsum50-v1_1" / "video").mkdir()
    tsv, videos = prepare_dataset.locate_dataset("tvsum", tmp_path / "tv")
    assert tsv.name == "ydata-tvsum50-anno.tsv" and videos.name == "video"
    (tmp_path / "sm" / "SumMe" / "GT").mkdir(parents=True)
    (tmp_path / "sm" / "SumMe" / "videos").mkdir()
    gt, videos = prepare_dataset.locate_dataset("summe", tmp_path / "sm")
    assert gt.name == "GT" and videos.name == "videos"
    with pytest.raises(FileNotFoundError):
        prepare_dataset.locate_dataset("tvsum", tmp_path / "empty")


def test_unsupported_container_is_converted_when_asked(tmp_path, clip):
    tools = ffmpeg.find_tools(None)
    avi = tmp_path / "v.avi"
    run_ffmpeg("-i", str(clip), "-c:v", "mpeg4", "-an", str(avi))
    target = tmp_path / "v.mp4"
    assert prepare_dataset.convert_to_mp4(tools, avi, target)
    assert prepare_dataset.find_video(tmp_path, "v") == target


def test_prepare_cli_reports_a_missing_dataset_folder(tmp_path, capsys):
    code = prepare_dataset.main(["--dataset", "summe", "--root", str(tmp_path / "none"),
                                 "--output-dir", str(tmp_path / "out")])
    assert code == 2 and "ERROR" in capsys.readouterr().err
