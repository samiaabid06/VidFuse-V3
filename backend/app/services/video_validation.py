"""Checks on uploaded video files: name, declared type, file signature and duration.

Only container headers are read; nothing is decoded. That is enough to reject
renamed non-video files and over-long videos. It does not prove a file is playable;
the media pipeline (a later phase) has to verify that.
"""

import os
import struct
from pathlib import Path
from typing import BinaryIO

# Fixed: each format needs matching parsing code below. extension -> accepted MIME types.
ALLOWED_TYPES: dict[str, tuple[str, ...]] = {
    ".mp4": ("video/mp4",),
    ".mov": ("video/quicktime",),
    ".webm": ("video/webm",),
    ".mkv": ("video/x-matroska", "video/matroska"),
}

_MAX_ELEMENTS = 10_000  # stops a crafted file from making us loop for a long time


class InvalidVideoError(Exception):
    """The message is safe to show to the user."""


class UnknownDurationError(InvalidVideoError):
    """The container is valid but its header does not state how long the video is."""


def clean_filename(name: str) -> str:
    """The last path component without control characters, for display only."""
    base = name.replace("\\", "/").rsplit("/", 1)[-1]
    base = "".join(c for c in base if c.isprintable()).strip()
    stem, ext = os.path.splitext(base)
    return stem[: 255 - len(ext)] + ext


def check_declared_type(filename: str, content_type: str) -> str:
    """Return the lower-case extension if extension and MIME type are allowed together."""
    ext = os.path.splitext(filename)[1].lower()
    if ext not in ALLOWED_TYPES:
        raise InvalidVideoError("Unsupported file type. Use MP4, MOV, WebM or MKV.")
    mime = content_type.split(";", 1)[0].strip().lower()
    if mime not in ALLOWED_TYPES[ext]:
        raise InvalidVideoError(f"The file's content type does not match a {ext} video.")
    return ext


def read_duration(path: Path, ext: str) -> float:
    """Verify the file signature for `ext` and return the duration in seconds."""
    size = path.stat().st_size
    try:
        with path.open("rb") as file:
            if ext in (".mp4", ".mov"):
                duration = _mp4_duration(file, size, ext)
            else:
                duration = _matroska_duration(file, size, "webm" if ext == ".webm" else "matroska")
    except (struct.error, IndexError, ValueError, OverflowError, OSError):
        raise InvalidVideoError("The file is damaged or is not a valid video.") from None
    if duration is None or not 0 < duration < float("inf"):
        raise UnknownDurationError(
            "Could not read the video's length. Re-export it and try again.")
    return duration


def _not_that_format(ext: str) -> InvalidVideoError:
    return InvalidVideoError(f"The file's contents are not a {ext} video.")


# ---------- MP4 / QuickTime ----------

def _mp4_boxes(file: BinaryIO, start: int, end: int):
    """Yield (type, payload_start, box_end) for the boxes between start and end."""
    position = start
    for _ in range(_MAX_ELEMENTS):
        if position + 8 > end:
            return
        file.seek(position)
        size, kind = struct.unpack(">I4s", file.read(8))
        header = 8
        if size == 1:
            size = struct.unpack(">Q", file.read(8))[0]
            header = 16
        elif size == 0:
            size = end - position
        if size < header or position + size > end:
            raise ValueError("bad box size")
        yield kind, position + header, position + size
        position += size


def _mp4_duration(file: BinaryIO, size: int, ext: str) -> float | None:
    file.seek(4)
    first = file.read(4)
    # Older QuickTime files have no 'ftyp' box.
    allowed_first = {b"ftyp"} if ext == ".mp4" else {b"ftyp", b"moov", b"mdat", b"wide", b"free"}
    if first not in allowed_first:
        raise _not_that_format(ext)
    for kind, start, end in _mp4_boxes(file, 0, size):
        if kind != b"moov":
            continue
        children = {}
        for child, child_start, _ in _mp4_boxes(file, start, end):
            children.setdefault(child, child_start)
        if b"mvex" in children:
            return None  # fragmented: this header covers the first fragment at most
        for child, child_start in children.items():
            if child != b"mvhd":
                continue
            file.seek(child_start)
            version = file.read(4)[0]
            if version == 1:
                _, _, timescale, length = struct.unpack(">QQIQ", file.read(28))
                unknown = 0xFFFFFFFFFFFFFFFF
            else:
                _, _, timescale, length = struct.unpack(">IIII", file.read(16))
                unknown = 0xFFFFFFFF
            if not timescale or length == unknown:
                return None
            return length / timescale
    return None


# ---------- Matroska / WebM ----------

_EBML, _DOCTYPE, _SEGMENT = 0x1A45DFA3, 0x4282, 0x18538067
_INFO, _TIMECODE_SCALE, _DURATION, _CLUSTER = 0x1549A966, 0x2AD7B1, 0x4489, 0x1F43B675


def _read_vint(file: BinaryIO, keep_marker: bool) -> int | None:
    """EBML variable-length integer. Returns None for the 'unknown size' value."""
    first = file.read(1)
    if not first or first[0] == 0:
        raise ValueError("bad vint")
    length = 9 - first[0].bit_length()
    rest = file.read(length - 1)
    if len(rest) != length - 1:
        raise ValueError("truncated vint")
    value = first[0] if keep_marker else first[0] & (0xFF >> length)
    for byte in rest:
        value = (value << 8) | byte
    if not keep_marker and value == (1 << (7 * length)) - 1:
        return None
    return value


def _elements(file: BinaryIO, start: int, end: int):
    """Yield (id, payload_start, element_end) for the elements between start and end."""
    position = start
    for _ in range(_MAX_ELEMENTS):
        if position >= end:
            return
        file.seek(position)
        element_id = _read_vint(file, keep_marker=True)
        size = _read_vint(file, keep_marker=False)
        payload = file.tell()
        element_end = end if size is None else payload + size
        if element_end > end:
            raise ValueError("element past end of file")
        yield element_id, payload, element_end
        position = element_end


def _read_payload(file: BinaryIO, start: int, end: int) -> bytes:
    if end - start > 64:
        raise ValueError("unexpectedly large value")
    file.seek(start)
    return file.read(end - start)


def _matroska_duration(file: BinaryIO, size: int, doctype: str) -> float | None:
    ext = ".webm" if doctype == "webm" else ".mkv"
    file.seek(0)
    if file.read(4) != _EBML.to_bytes(4, "big"):
        raise _not_that_format(ext)

    found_doctype = None
    for element_id, start, end in _elements(file, 0, size):
        if element_id == _EBML:
            for child, child_start, child_end in _elements(file, start, end):
                if child == _DOCTYPE:
                    found_doctype = _read_payload(file, child_start, child_end).rstrip(b"\0").decode("ascii")
            if found_doctype != doctype:
                raise _not_that_format(ext)
        elif element_id == _SEGMENT:
            for child, child_start, child_end in _elements(file, start, end):
                if child == _CLUSTER:  # media data starts; the header had no duration
                    return None
                if child == _INFO:
                    return _segment_duration(file, child_start, child_end)
            return None
    return None


def _segment_duration(file: BinaryIO, start: int, end: int) -> float | None:
    scale, ticks = 1_000_000, None  # default: milliseconds
    for element_id, child_start, child_end in _elements(file, start, end):
        if element_id == _TIMECODE_SCALE:
            scale = int.from_bytes(_read_payload(file, child_start, child_end), "big")
        elif element_id == _DURATION:
            raw = _read_payload(file, child_start, child_end)
            ticks = struct.unpack(">f" if len(raw) == 4 else ">d", raw)[0]
    return None if ticks is None else ticks * scale / 1_000_000_000
