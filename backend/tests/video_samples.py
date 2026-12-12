"""Tiny container headers for tests. They have a real structure but no media data."""

import struct


def _box(kind: bytes, payload: bytes) -> bytes:
    return struct.pack(">I4s", 8 + len(payload), kind) + payload


def mp4(seconds: float = 10, version: int = 0, brand: bytes = b"isom", padding: int = 0) -> bytes:
    if version == 1:
        times = struct.pack(">QQIQ", 0, 0, 1000, int(seconds * 1000))
    else:
        times = struct.pack(">IIII", 0, 0, 1000, int(seconds * 1000))
    mvhd = _box(b"mvhd", bytes([version, 0, 0, 0]) + times)
    # 'mdat' first: many recorders put 'moov' at the end of the file.
    return _box(b"ftyp", brand + bytes(4)) + _box(b"mdat", bytes(padding)) + _box(b"moov", mvhd)


def quicktime_without_ftyp(seconds: float = 10) -> bytes:
    return mp4(seconds)[16:]


def _element(element_id: int, payload: bytes, unknown_size: bool = False) -> bytes:
    raw_id = element_id.to_bytes((element_id.bit_length() + 7) // 8, "big")
    size = b"\x01\xff\xff\xff\xff\xff\xff\xff" if unknown_size else (0x01 << 56 | len(payload)).to_bytes(8, "big")
    return raw_id + size + payload


def matroska(seconds: float | None = 10, doctype: str = "webm", unknown_size: bool = False) -> bytes:
    header = _element(0x1A45DFA3, _element(0x4282, doctype.encode()))
    info = _element(0x2AD7B1, (1_000_000).to_bytes(3, "big"))
    if seconds is not None:
        info += _element(0x4489, struct.pack(">d", seconds * 1000))
    segment = _element(0x1549A966, info) + _element(0x1F43B675, bytes(16))
    return header + _element(0x18538067, segment, unknown_size)
