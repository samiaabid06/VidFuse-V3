"""Turn bin scores into a short list of clips: segments, 0/1 knapsack, merged moments."""

import numpy as np

from app.ml.grid import bin_count


def build_segments(
    scenes: list[tuple[float, float]], n_bins: int, step: float, max_seconds: float,
    min_seconds: float,
) -> list[tuple[int, int]]:
    """Selectable units as inclusive bin ranges (first, last), covering every bin once.

    Detected scenes are cut at `max_seconds`, so one long scene cannot use up the budget, and
    pieces shorter than `min_seconds` are joined to their neighbour."""
    max_bins = max(int(round(max_seconds / step)), 1)
    min_bins = max(int(round(min_seconds / step)), 1)
    cuts = {0, n_bins}
    for start, _end in scenes:
        cuts.add(min(max(int(round(start / step)), 0), n_bins))
    edges = sorted(cuts)
    pieces: list[tuple[int, int]] = []
    for lo, hi in zip(edges, edges[1:]):
        parts = max(int(np.ceil((hi - lo) / max_bins)), 1)
        size = (hi - lo) / parts
        for k in range(parts):
            a, b = lo + int(round(k * size)), lo + int(round((k + 1) * size))
            if b > a:
                pieces.append((a, b - 1))
    merged: list[tuple[int, int]] = []
    for a, b in pieces:
        if merged and (b - a + 1 < min_bins or merged[-1][1] - merged[-1][0] + 1 < min_bins):
            if b - merged[-1][0] + 1 <= max_bins * 2:
                merged[-1] = (merged[-1][0], b)
                continue
        merged.append((a, b))
    return merged


def knapsack(values: list[float], weights: list[int], capacity: int) -> list[int]:
    """0/1 knapsack by dynamic programming. Returns the chosen item indices."""
    n = len(values)
    table = np.zeros((n + 1, capacity + 1))
    for i in range(1, n + 1):
        w, v = weights[i - 1], values[i - 1]
        table[i] = table[i - 1]
        if w <= capacity:
            table[i, w:] = np.maximum(table[i - 1, w:], table[i - 1, : capacity + 1 - w] + v)
    chosen, c = [], capacity
    for i in range(n, 0, -1):
        if table[i, c] != table[i - 1, c]:
            chosen.append(i - 1)
            c -= weights[i - 1]
    return sorted(chosen)


def select_clips(
    scores: np.ndarray, segments: list[tuple[int, int]], ratio: float, min_seconds: float,
    step: float,
) -> list[tuple[int, int]]:
    """Choose segments that fit in `ratio` of the video and maximise total score; adjacent
    chosen segments are merged into one clip. Returns inclusive bin ranges in time order."""
    n_bins = len(scores)
    min_bins = min(max(int(np.ceil(min_seconds / step)), 1), n_bins)
    capacity = max(int(np.floor(ratio * n_bins)), min_bins)
    weights = [b - a + 1 for a, b in segments]
    values = [float(scores[a: b + 1].sum()) for a, b in segments]
    chosen = knapsack(values, weights, capacity)
    if not chosen:  # every segment is longer than the budget: take the best window instead
        best = max(range(0, n_bins - capacity + 1), key=lambda s: scores[s: s + capacity].sum())
        return [(best, best + capacity - 1)]
    clips: list[tuple[int, int]] = []
    for i in chosen:
        a, b = segments[i]
        if clips and a == clips[-1][1] + 1:
            clips[-1] = (clips[-1][0], b)
        else:
            clips.append((a, b))
    return clips


def clip_times(clips: list[tuple[int, int]], step: float, duration: float) -> list[tuple[float, float]]:
    return [(a * step, min((b + 1) * step, duration)) for a, b in clips]


__all__ = ["bin_count", "build_segments", "clip_times", "knapsack", "select_clips"]
