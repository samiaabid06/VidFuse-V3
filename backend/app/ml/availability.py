"""Whether the AI libraries are installed, checked without importing them (they are large)."""

from importlib.util import find_spec

REQUIRED = ("torch", "open_clip", "faster_whisper", "sentence_transformers", "librosa")


def missing_libraries() -> list[str]:
    return [name for name in REQUIRED if find_spec(name) is None]


def available() -> bool:
    return not missing_libraries()
