"""The extraction pipeline on real files."""

import json
import subprocess

import pytest

from app.core.config import get_settings
from app.media import ffmpeg
from app.media.errors import Cancelled, MediaError
from app.media.pipeline import process_video
from media_samples import damaged_middle, run_ffmpeg, three_scenes, truncated


@pytest.fixture(scope="module")
def tools():
    return ffmpeg.find_tools(None)


@pytest.fixture(scope="module")
def clip(tmp_path_factory):
    return three_scenes(tmp_path_factory.mktemp("media") / "clip.mp4")


def process(tools, video, tmp_path, cancel=lambda: False, stages=None):
    output = tmp_path / "out"
    metadata = process_video(
        tools, get_settings(), video, output, (stages if stages is not None else []).append, cancel
    )
    return metadata, output


def read(output, name):
    return json.loads((output / name).read_text())


def test_metadata_frames_and_scenes(tools, clip, tmp_path, data_dir):
    stages = []
    metadata, output = process(tools, clip, tmp_path, stages=stages)

    assert stages == ["probe", "frames", "scenes", "saving"]
    assert (metadata["width"], metadata["height"], metadata["rotation"]) == (160, 120, 0)
    assert metadata["fps"] == 10 and metadata["frame_count"] == 60
    assert metadata["duration_seconds"] == pytest.approx(6, abs=0.05)
    assert (metadata["video_codec"], metadata["audio_codec"], metadata["has_audio"]) == ("h264", "aac", True)

    frames = read(output, "frames.json")
    assert [f["time"] for f in frames] == [0, 1, 2, 3, 4, 5]
    assert metadata["sampled_frame_count"] == 6
    assert sorted(p.name for p in (output / "frames").iterdir()) == [f"{i:06d}.jpg" for i in range(6)]

    scenes = read(output, "scenes.json")
    assert [(s["start"], s["end"]) for s in scenes] == [(0, 2), (2, 4), (4, 6)]
    assert metadata["scene_count"] == 3

    assert read(output, "metadata.json") == metadata
    assert metadata["extractor"]["frame_sample_interval_seconds"] == 1.0
    assert metadata["extractor"]["scenedetect"] and metadata["extractor"]["ffmpeg"]


def test_sampling_interval_and_width_are_configurable(tools, clip, tmp_path, data_dir, monkeypatch):
    monkeypatch.setattr(get_settings(), "frame_sample_interval_seconds", 2.5)
    monkeypatch.setattr(get_settings(), "frame_max_width", 64)
    _, output = process(tools, clip, tmp_path)
    assert [f["time"] for f in read(output, "frames.json")] == [0, 2.5, 5]
    size = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "stream=width,height", "-of", "csv=p=0",
         str(output / "frames" / "000000.jpg")], capture_output=True, text=True, check=True,
    ).stdout.strip()
    assert size == "64,48"


def test_the_same_input_and_settings_give_the_same_result(tools, clip, tmp_path, data_dir):
    first, out_a = process(tools, clip, tmp_path / "a")
    second, out_b = process(tools, clip, tmp_path / "b")
    assert first == second
    assert (out_a / "frames/000003.jpg").read_bytes() == (out_b / "frames/000003.jpg").read_bytes()


@pytest.mark.parametrize("ext", ["mov", "webm", "mkv"])
def test_other_containers_without_audio(tools, tmp_path, data_dir, ext):
    video = tmp_path / f"v.{ext}"
    run_ffmpeg("-f", "lavfi", "-i", "testsrc=d=4:s=160x120:r=10", video)
    metadata, _ = process(tools, video, tmp_path)
    assert metadata["frame_count"] == 40 and metadata["has_audio"] is False
    assert metadata["scene_count"] == 1


def test_rotated_video_reports_display_size(tools, clip, tmp_path, data_dir):
    rotated = tmp_path / "rotated.mp4"
    run_ffmpeg("-display_rotation", "90", "-i", clip, "-c", "copy", rotated)
    metadata, _ = process(tools, rotated, tmp_path)
    assert (metadata["width"], metadata["height"]) == (120, 160)
    assert metadata["rotation"] in (90, 270)


def test_audio_longer_than_video_is_not_mistaken_for_damage(tools, tmp_path, data_dir):
    video = tmp_path / "long_audio.mkv"
    run_ffmpeg("-f", "lavfi", "-i", "testsrc=d=3:s=160x120:r=10", "-f", "lavfi", "-i", "sine=d=8", video)
    metadata, _ = process(tools, video, tmp_path)
    assert metadata["frame_count"] == 30


@pytest.mark.parametrize("make", ["truncated", "damaged", "garbage", "audio_only"])
def test_corrupted_or_unusable_videos_are_rejected(tools, clip, tmp_path, data_dir, make):
    video = tmp_path / "v.mp4"
    if make == "truncated":
        truncated(clip, video)
    elif make == "damaged":
        damaged_middle(video)
    elif make == "garbage":
        video.write_bytes(b"\0\0\0\x18ftypisom" + b"nonsense" * 200)
    else:
        run_ffmpeg("-f", "lavfi", "-i", "sine=d=3", video)
    with pytest.raises(MediaError) as error:
        process(tools, video, tmp_path)
    assert str(tmp_path) not in str(error.value)  # safe to show to the user


@pytest.mark.parametrize(
    "setting,value,message",
    [
        ("max_video_duration_seconds", 4, "too long"),
        ("max_video_pixels", 1000, "resolution"),
    ],
)
def test_limits_are_enforced_on_measured_values(
    tools, clip, tmp_path, data_dir, monkeypatch, setting, value, message
):
    monkeypatch.setattr(get_settings(), setting, value)
    with pytest.raises(MediaError, match=message):
        process(tools, clip, tmp_path)


def test_a_header_that_understates_the_length_is_caught(tools, clip, tmp_path, data_dir, monkeypatch):
    monkeypatch.setattr(get_settings(), "max_video_duration_seconds", 4)
    honest = ffmpeg.probe
    monkeypatch.setattr(
        ffmpeg, "probe",
        lambda *a: ffmpeg.Probe(**{**honest(*a).__dict__, "video_duration": 2.0}),
    )
    with pytest.raises(MediaError, match="too long"):
        process(tools, clip, tmp_path)


def test_cancellation_stops_processing(tools, clip, tmp_path, data_dir):
    with pytest.raises(Cancelled):
        process(tools, clip, tmp_path, cancel=lambda: True)


@pytest.mark.parametrize(
    "configured,searched",
    [(None, None), ("ffmpeg", None), ("program", "folder"), ("folder", "folder")],
)
def test_where_ffmpeg_path_makes_us_look(tmp_path, monkeypatch, configured, searched):
    (tmp_path / "ffmpeg").write_bytes(b"")
    values = {"program": str(tmp_path / "ffmpeg"), "folder": str(tmp_path)}
    looked = []
    monkeypatch.setattr(ffmpeg.shutil, "which", lambda name, path=None: looked.append(path) or name)
    monkeypatch.setattr(
        ffmpeg.subprocess, "run", lambda *a, **k: subprocess.CompletedProcess(a, 0, "ffmpeg version 6.0")
    )
    assert ffmpeg.find_tools(values.get(configured, configured)).version == "6.0"
    assert looked == [values.get(searched)] * 2


def test_a_missing_ffmpeg_is_reported(tmp_path):
    with pytest.raises(RuntimeError, match="FFmpeg was not found"):
        ffmpeg.find_tools(str(tmp_path))
