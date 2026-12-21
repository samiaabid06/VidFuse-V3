"""Probing and frame sampling with the ffprobe and ffmpeg programs."""

import json
import logging
import os
import re
import shutil
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

from app.media.errors import CancelCheck, Cancelled, MediaError

logger = logging.getLogger("vidfuse.media")

# Only read local files, and only with the demuxer that matches the accepted type, so a
# crafted upload cannot make FFmpeg open other files or network addresses.
_SHOWINFO = re.compile(r"showinfo@(all|pick) @ [^\]]*\] n:\s*\d+ pts:\s*\S+\s+pts_time:\s*(\S+)")


@dataclass(frozen=True)
class Tools:
    ffmpeg: str
    ffprobe: str
    version: str


@dataclass(frozen=True)
class Probe:
    width: int
    height: int
    rotation: int
    fps: float  # 0 if the file does not say
    duration: float | None  # of the whole file, as declared
    video_duration: float | None  # expected length of the video stream, if it can be known
    video_codec: str
    audio_codec: str | None


@dataclass(frozen=True)
class Sampled:
    times: list[float]  # one per saved frame: 000000.jpg, 000001.jpg, ...
    frame_count: int  # every frame that was decoded
    last_time: float


def find_tools(ffmpeg_path: str | None) -> Tools:
    """Locate ffmpeg and ffprobe. `ffmpeg_path` may be the program or its folder."""
    folder = None
    # A bare program name such as "ffmpeg" means: look on PATH.
    if ffmpeg_path and Path(ffmpeg_path).name != ffmpeg_path:
        path = Path(ffmpeg_path)
        folder = str(path if path.is_dir() else path.parent)
    ffmpeg = shutil.which("ffmpeg", path=folder)
    ffprobe = shutil.which("ffprobe", path=folder)
    if not ffmpeg or not ffprobe:
        raise RuntimeError(
            "FFmpeg was not found. Install it and add it to PATH, or set FFMPEG_PATH."
        )
    output = subprocess.run(
        [ffmpeg, "-version"], capture_output=True, text=True, check=True, timeout=30
    ).stdout
    return Tools(ffmpeg, ffprobe, output.split()[2])


def _isolated_process() -> dict:
    # Keeps Ctrl+C from reaching FFmpeg directly; the worker stops it itself.
    if os.name == "nt":
        return {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP}
    return {"start_new_session": True}


def _run(args: list[str], folder: Path, timeout: float, cancel: CancelCheck) -> tuple[int, Path, Path]:
    """Run a program with output in files, stopping it on timeout or cancellation."""
    out, err = folder / "command.out", folder / "command.log"
    deadline = time.monotonic() + timeout
    with out.open("wb") as stdout, err.open("wb") as stderr:
        process = subprocess.Popen(
            args, cwd=folder, stdin=subprocess.DEVNULL, stdout=stdout, stderr=stderr,
            **_isolated_process(),
        )
        try:
            while process.poll() is None:
                if cancel():
                    raise Cancelled
                if time.monotonic() > deadline:
                    raise MediaError(f"Processing took longer than {int(timeout)} seconds.")
                time.sleep(0.05)
        finally:
            if process.poll() is None:
                process.kill()
                process.wait()
    return process.returncode, out, err


def _number(value) -> float | None:
    """ffprobe values: '12.5', '30000/1001', '00:00:07.000', 'N/A'."""
    try:
        text = str(value)
        if ":" in text:
            hours, minutes, seconds = text.split(":")
            return int(hours) * 3600 + int(minutes) * 60 + float(seconds)
        if "/" in text:
            top, bottom = text.split("/")
            return float(top) / float(bottom)
        return float(text)
    except (ValueError, ZeroDivisionError):
        return None


def probe(tools: Tools, video: Path, folder: Path, timeout: float, cancel: CancelCheck) -> Probe:
    code, out, _ = _run(
        [tools.ffprobe, "-v", "error", "-protocol_whitelist", "file", "-print_format", "json", "-show_format", "-show_streams",
         str(video.resolve())],
        folder, timeout, cancel,
    )
    if code != 0:
        raise MediaError("The video could not be read. It may be damaged or incomplete.")
    data = json.loads(out.read_text(encoding="utf-8", errors="replace"))
    streams = data.get("streams", [])
    video_stream = next(
        (s for s in streams
         if s.get("codec_type") == "video" and not s.get("disposition", {}).get("attached_pic")),
        None,
    )
    if video_stream is None or not video_stream.get("width") or not video_stream.get("height"):
        raise MediaError("The file has no readable video track.")
    audio = next((s for s in streams if s.get("codec_type") == "audio"), None)

    rotation = 0
    for side in video_stream.get("side_data_list", []):
        rotation = int(_number(side.get("rotation")) or rotation)
    rotation = (rotation or int(_number(video_stream.get("tags", {}).get("rotate")) or 0)) % 360
    width, height = video_stream["width"], video_stream["height"]
    if rotation in (90, 270):
        width, height = height, width

    duration = _number(data.get("format", {}).get("duration"))
    video_duration = _number(video_stream.get("duration")) or _number(
        video_stream.get("tags", {}).get("DURATION")
    )
    if video_duration is None and audio is None:
        video_duration = duration  # with audio, the file may rightly be longer than the video
    return Probe(
        width=width,
        height=height,
        rotation=rotation,
        fps=_number(video_stream.get("avg_frame_rate")) or 0,
        duration=duration,
        video_duration=video_duration,
        video_codec=video_stream.get("codec_name", "unknown"),
        audio_codec=audio.get("codec_name", "unknown") if audio else None,
    )


def measure_duration(
    tools: Tools, video: Path, folder: Path, timeout: float, cancel: CancelCheck
) -> float | None:
    """Length in seconds of a file whose header does not state it, as recorders and streaming
    downloads write it. Reads the packet times if ffprobe has no other answer; decodes nothing."""
    info = probe(tools, video, folder, timeout, cancel)
    if info.duration:
        return info.duration
    code, out, _ = _run(
        [tools.ffprobe, "-v", "error", "-protocol_whitelist", "file", "-select_streams", "v:0",
         "-show_entries", "packet=pts_time,duration_time", "-of", "csv=p=0",
         str(video.resolve())],
        folder, timeout, cancel,
    )
    if code != 0:
        raise MediaError("The video could not be read. It may be damaged or incomplete.")
    last = 0.0
    with out.open(encoding="utf-8", errors="replace") as lines:
        for line in lines:
            values = [_number(v) for v in line.strip().split(",")[:2]]
            if values[0] is not None:
                last = max(last, values[0] + ((values[1] if len(values) > 1 else 0) or 0))
    return last or None


def sample_frames(
    tools: Tools, video: Path, folder: Path, interval: float, max_width: int,
    max_seconds: float, timeout: float, cancel: CancelCheck,
) -> Sampled:
    """Decode the whole video once, saving the first frame of every interval as a JPEG."""
    bucket = f"floor((t+0.0005)/{interval})"
    previous = f"floor((prev_selected_t+0.0005)/{interval})"
    filters = (
        "setpts=PTS-STARTPTS,showinfo@all=checksum=0,"
        f"select='isnan(prev_selected_t)+gt({bucket},{previous})',"
        f"scale=w='min(iw,{max_width})':h=-2,showinfo@pick=checksum=0"
    )
    code, _, log = _run(
        [tools.ffmpeg, "-hide_banner", "-nostdin", "-nostats", "-loglevel", "info", "-xerror",
         "-protocol_whitelist", "file", "-i", str(video.resolve()),
         "-map", "0:v:0", "-an", "-sn", "-t", str(max_seconds), "-vf", filters,
         "-fps_mode", "vfr", "-q:v", "3", "-start_number", "0", "%06d.jpg"],
        folder, timeout, cancel,
    )
    times: dict[str, list[float]] = {"all": [], "pick": []}
    out_of_space = False
    content = log.read_text(encoding="utf-8", errors="replace")
    out_of_space = "No space left on device" in content
    for found in _SHOWINFO.finditer(content):
        times[found[1]].append(_number(found[2]) or 0.0)
    if out_of_space:
        raise OSError("No space left on device")  # not the video's fault; worth retrying
    if code != 0 or not times["pick"]:
        raise MediaError("The video could not be decoded. It may be damaged or incomplete.")
    if len(list(folder.glob("*.jpg"))) != len(times["pick"]):
        raise RuntimeError("frame files do not match FFmpeg's report")
    return Sampled(
        [round(t, 3) for t in times["pick"]], len(times["all"]), max(times["all"])
    )


def extract_audio(
    tools: Tools, video: Path, wav: Path, sample_rate: int, timeout: float, cancel: CancelCheck
) -> None:
    """Decode the first audio track to a mono 16-bit WAV at `sample_rate`.

    Second 0 of the WAV is second 0 of the video: audio that starts late, or has holes in it,
    is padded with silence. Otherwise every transcript time after that point would be early."""
    folder = wav.parent
    code, _, log = _run(
        [tools.ffmpeg, "-hide_banner", "-nostdin", "-nostats", "-loglevel", "error", "-y",
         "-protocol_whitelist", "file", "-i", str(video.resolve()),
         "-map", "0:a:0", "-vn", "-sn", "-af", "aresample=async=1:first_pts=0", "-ac", "1", "-ar", str(sample_rate),
         "-c:a", "pcm_s16le", "-f", "wav", wav.name],
        folder, timeout, cancel,
    )
    text = log.read_text(encoding="utf-8", errors="replace") if log.exists() else ""
    for leftover in (folder / "command.out", folder / "command.log"):
        leftover.unlink(missing_ok=True)
    if "No space left on device" in text:
        raise OSError("No space left on device")
    if code != 0 or not wav.is_file() or wav.stat().st_size < 100:
        raise MediaError("The audio track could not be decoded.")


def render_highlight(
    tools: Tools, video: Path, output: Path, clips: list[tuple[float, float]], has_audio: bool,
    timeout: float, cancel: CancelCheck,
) -> None:
    """Cut `clips` (start, end seconds) out of `video` and join them into one H.264/AAC MP4.

    The filter graph goes through a script file, so the number of clips cannot overflow the
    command line (a real limit on Windows)."""
    folder = output.parent
    lines = []
    for i, (start, end) in enumerate(clips):
        lines.append(f"[0:v:0]trim=start={start:.3f}:end={end:.3f},setpts=PTS-STARTPTS[v{i}]")
        if has_audio:
            lines.append(f"[0:a:0]atrim=start={start:.3f}:end={end:.3f},asetpts=PTS-STARTPTS[a{i}]")
    joined = "".join(f"[v{i}]" + (f"[a{i}]" if has_audio else "") for i in range(len(clips)))
    audio = ":a=1" if has_audio else ":a=0"
    lines.append(f"{joined}concat=n={len(clips)}:v=1{audio}[vc]" + ("[ac]" if has_audio else ""))
    lines.append("[vc]scale=trunc(iw/2)*2:trunc(ih/2)*2,format=yuv420p[vo]")
    script = folder / "highlight.filter"
    script.write_text(";\n".join(lines), encoding="utf-8")
    def build(script_option: str) -> list[str]:
        args = [tools.ffmpeg, "-hide_banner", "-nostdin", "-nostats", "-loglevel", "error", "-y",
                "-protocol_whitelist", "file", "-i",
                str(video.resolve()), script_option, script.name, "-map", "[vo]"]
        if has_audio:
            args += ["-map", "[ac]", "-c:a", "aac", "-b:a", "128k"]
        return args + ["-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
                       "-movflags", "+faststart", output.name]

    # FFmpeg 7+ reads the graph with "-/filter_complex"; older versions only know
    # "-filter_complex_script". Try the new form first and fall back on "unrecognized option".
    code, _, log = _run(build("-/filter_complex"), folder, timeout, cancel)
    text = log.read_text(encoding="utf-8", errors="replace") if log.exists() else ""
    if code != 0 and "Unrecognized option" in text:
        code, _, log = _run(build("-filter_complex_script"), folder, timeout, cancel)
        text = log.read_text(encoding="utf-8", errors="replace") if log.exists() else ""
    for leftover in (script, folder / "command.out", folder / "command.log"):
        leftover.unlink(missing_ok=True)
    if "No space left on device" in text:
        raise OSError("No space left on device")
    if code != 0 or not output.is_file() or output.stat().st_size < 100:
        # FFmpeg names the input file in its output: log it, never show it to the video's owner.
        logger.error("FFmpeg could not render a highlight: %s", text.strip()[-1800:] or f"exit code {code}")
        raise MediaError("The highlight video could not be created.")


def verify_highlight(
    tools: Tools, output: Path, expected_seconds: float, has_audio: bool, timeout: float,
    cancel: CancelCheck,
) -> None:
    """Check the rendered highlight with ffprobe: H.264 video, AAC audio when the source has
    audio, and a duration close to the sum of the selected clips. A broken file is an error,
    never a 'completed' result."""
    try:
        info = probe(tools, output, output.parent, timeout, cancel)
    except MediaError:
        output.unlink(missing_ok=True)
        raise MediaError("The highlight video was created but is not readable.") from None
    finally:
        for leftover in (output.parent / "command.out", output.parent / "command.log"):
            leftover.unlink(missing_ok=True)
    problems = []
    if info.video_codec != "h264":
        problems.append(f"video codec {info.video_codec}")
    if has_audio and info.audio_codec != "aac":
        problems.append("audio is not AAC")
    if info.duration is None or info.duration <= 0 or \
            abs(info.duration - expected_seconds) > max(1.5, 0.1 * expected_seconds):
        problems.append("its duration does not match the selected moments")
    if problems:
        output.unlink(missing_ok=True)
        raise MediaError("The highlight video failed its check (" + "; ".join(problems) + ").")
