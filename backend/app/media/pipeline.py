"""One video in, a folder of artifacts and measured metadata out."""

import json
from collections.abc import Callable
from pathlib import Path

from app.core.config import Settings
from app.media import ffmpeg, scenes
from app.media.errors import CancelCheck, Cancelled, MediaError

PIPELINE_VERSION = "1"


def process_video(
    tools: ffmpeg.Tools,
    settings: Settings,
    video: Path,
    output: Path,
    on_stage: Callable[[str], None],
    cancel: CancelCheck,
) -> dict:
    """Write frames/, frames.json, scenes.json and metadata.json into `output`.

    Returns the measured metadata, with the field names of the VideoMedia table."""
    timeout = settings.media_command_timeout_seconds
    limit = settings.max_video_duration_seconds
    too_long = MediaError(f"The video is too long. The limit is {limit} seconds.")
    frames_dir = output / "frames"
    frames_dir.mkdir(parents=True)

    def stage(name: str) -> None:
        if cancel():
            raise Cancelled
        on_stage(name)

    stage("probe")
    info = ffmpeg.probe(tools, video, output, timeout, cancel)
    if info.width * info.height > settings.max_video_pixels:
        raise MediaError(f"The resolution {info.width}x{info.height} is larger than allowed.")
    if (info.video_duration or 0) > limit + 0.5:
        raise too_long

    stage("frames")
    sampled = ffmpeg.sample_frames(
        tools, video, frames_dir, settings.frame_sample_interval_seconds,
        settings.frame_max_width, limit + 5, timeout, cancel,
    )
    frame_time = 1 / info.fps if info.fps > 0 else 0
    duration = sampled.last_time + frame_time
    if duration > limit + 0.5:
        raise too_long
    # FFmpeg can exit successfully after decoding only part of a damaged file.
    expected = info.video_duration
    if expected and duration < expected - max(1.0, expected * 0.05):
        raise MediaError(
            f"Only {duration:.0f} of {expected:.0f} seconds could be decoded. "
            "The file is damaged or incomplete."
        )
    for leftover in (frames_dir / "command.out", frames_dir / "command.log",
                     output / "command.out", output / "command.log"):
        leftover.unlink(missing_ok=True)

    stage("scenes")
    found, frames_read = scenes.detect_scenes(
        video, settings.scene_detection_threshold, settings.scene_min_length_seconds,
        timeout, cancel,
    )
    if frames_read < sampled.frame_count * 0.9 or not found:
        raise MediaError("Scene detection could not read the whole video.")

    stage("saving")
    extractor = {
        "pipeline": PIPELINE_VERSION,
        "ffmpeg": tools.version,
        **scenes.versions(),
        "frame_sample_interval_seconds": settings.frame_sample_interval_seconds,
        "frame_max_width": settings.frame_max_width,
        "scene_detector": "ContentDetector",
        "scene_detection_threshold": settings.scene_detection_threshold,
        "scene_min_length_seconds": settings.scene_min_length_seconds,
    }
    metadata = {
        "width": info.width,
        "height": info.height,
        "rotation": info.rotation,
        "fps": round(info.fps or sampled.frame_count / duration, 3),
        "frame_count": sampled.frame_count,
        "duration_seconds": round(duration, 3),
        "video_codec": info.video_codec,
        "audio_codec": info.audio_codec,
        "has_audio": info.audio_codec is not None,
        "sampled_frame_count": len(sampled.times),
        "scene_count": len(found),
        "extractor": extractor,
    }
    _write_json(output / "frames.json", [
        {"index": i, "file": f"frames/{i:06d}.jpg", "time": t} for i, t in enumerate(sampled.times)
    ])
    _write_json(output / "scenes.json", [
        {"index": i, "start": round(start, 3), "end": round(end, 3)}
        for i, (start, end) in enumerate(found)
    ])
    _write_json(output / "metadata.json", metadata)
    return metadata


def _write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, indent=2), encoding="utf-8")
