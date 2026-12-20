"""Scene boundaries with PySceneDetect (content-aware cuts, CPU)."""

import threading
import time
from pathlib import Path

import cv2
import scenedetect
from scenedetect import ContentDetector, SceneManager, open_video

from app.media.errors import CancelCheck, Cancelled, MediaError


def versions() -> dict[str, str]:
    return {"scenedetect": scenedetect.__version__, "opencv": cv2.__version__}


def detect_scenes(
    video: Path, threshold: float, min_length: float, timeout: float, cancel: CancelCheck
) -> tuple[list[tuple[float, float]], int]:
    """Return (start, end) seconds of each scene, and the number of frames read."""
    try:
        stream = open_video(str(video))
    except Exception as error:  # the backend raises several unrelated types
        raise MediaError("Scene detection cannot read this video's format.") from error
    manager = SceneManager()
    # A float means seconds (an int would mean frames).
    manager.add_detector(ContentDetector(threshold=threshold, min_scene_len=float(min_length)))

    finished, deadline, timed_out = threading.Event(), time.monotonic() + timeout, []

    def watch():
        while not finished.wait(0.1):
            if time.monotonic() > deadline:
                timed_out.append(True)
            if timed_out or cancel():
                manager.stop()

    watcher = threading.Thread(target=watch, daemon=True)
    watcher.start()
    try:
        frames_read = manager.detect_scenes(stream)
    finally:
        finished.set()
        watcher.join()
        close = getattr(stream, "close", None)
        if callable(close):
            close()
    if cancel():
        raise Cancelled
    if timed_out:
        raise MediaError(f"Processing took longer than {int(timeout)} seconds.")
    scenes = manager.get_scene_list(start_in_scene=True)
    return [(start.seconds, end.seconds) for start, end in scenes], frames_read
