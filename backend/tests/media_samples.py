"""Real videos made with FFmpeg for the processing tests (FFmpeg must be installed)."""

import subprocess
from pathlib import Path


def run_ffmpeg(*args) -> None:
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", *map(str, args)],
        check=True, capture_output=True, stdin=subprocess.DEVNULL, timeout=120,
    )


def three_scenes(path: Path, audio: bool = True, size: str = "160x120") -> Path:
    """6 seconds at 10 fps: red, then green, then blue, two seconds each."""
    args = []
    for colour in ("red", "green", "blue"):
        args += ["-f", "lavfi", "-i", f"color={colour}:s={size}:r=10:d=2"]
    if audio:
        args += ["-f", "lavfi", "-i", "sine=d=6"]
    args += ["-filter_complex", "concat=n=3:v=1:a=0[v]", "-map", "[v]"]
    if audio:
        args += ["-map", "3:a", "-shortest"]
    run_ffmpeg(*args, "-pix_fmt", "yuv420p", "-movflags", "+faststart", path)
    return path


def truncated(source: Path, path: Path) -> Path:
    data = source.read_bytes()
    path.write_bytes(data[: int(len(data) * 0.6)])
    return path


def damaged_middle(path: Path) -> Path:
    """A valid header and duration, with unreadable picture data part of the way in."""
    run_ffmpeg("-f", "lavfi", "-i", "testsrc=d=6:s=160x120:r=10", "-pix_fmt", "yuv420p",
               "-movflags", "+faststart", path)
    data = bytearray(path.read_bytes())
    start = data.find(b"mdat") + len(data) // 3
    data[start : start + 3000] = b"\x5a" * 3000
    path.write_bytes(data)
    return path


def varied_clip(path: Path, audio: bool = True, size: str = "160x120") -> Path:
    """12 seconds at 10 fps: red, green, blue, yellow (3 s each). The audio is a quiet tone
    for the first 6 seconds and a loud, higher tone for the last 6."""
    args = []
    for colour in ("red", "green", "blue", "yellow"):
        args += ["-f", "lavfi", "-i", f"color={colour}:s={size}:r=10:d=3"]
    if audio:
        args += ["-f", "lavfi", "-i", "sine=f=300:d=6,volume=0.03",
                 "-f", "lavfi", "-i", "sine=f=1800:d=6,volume=0.9"]
    graph = "concat=n=4:v=1:a=0[v]"
    if audio:
        graph += ";[4:a][5:a]concat=n=2:v=0:a=1[a]"
    args += ["-filter_complex", graph, "-map", "[v]"]
    if audio:
        args += ["-map", "[a]"]
    run_ffmpeg(*args, "-pix_fmt", "yuv420p", "-movflags", "+faststart", path)
    return path
