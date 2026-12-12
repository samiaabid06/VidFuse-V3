"""A small file the worker keeps touching, so the API can tell whether it is alive."""

import time

from app.core.config import Settings

BEAT_SECONDS = 2
_ALIVE_WITHIN_SECONDS = 20


def _file(settings: Settings):
    return settings.data_path / "worker.alive"


def beat(settings: Settings) -> None:
    path = _file(settings)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.touch()


def is_running(settings: Settings) -> bool:
    try:
        return time.time() - _file(settings).stat().st_mtime < _ALIVE_WITHIN_SECONDS
    except OSError:
        return False
