"""One shared time grid for all modalities (ENV-CONTRACT.md, section H).

Bin i covers [i * step, (i + 1) * step) seconds. `step` is FRAME_SAMPLE_INTERVAL_SECONDS,
so each sampled frame belongs to exactly one bin. Pure functions, no heavy imports.
"""

import math

import numpy as np

# The media pipeline uses the same offset when it assigns frames to intervals.
_EPSILON = 0.0005


def bin_count(duration: float, step: float) -> int:
    return max(1, math.ceil(duration / step - 1e-9))


def time_to_bin(t: float, step: float) -> int:
    return int(math.floor((t + _EPSILON) / step))


def aggregate_mean(
    times: np.ndarray, values: np.ndarray, step: float, n_bins: int
) -> tuple[np.ndarray, np.ndarray]:
    """Average timestamped values into grid bins.

    `times` (N,) seconds, `values` (N, F). Returns (n_bins, F) and a boolean mask (n_bins,)
    that is False for bins that received no value. Masked rows are zeros and must not be
    used without the mask."""
    values = np.asarray(values, dtype=np.float64)
    out = np.zeros((n_bins, values.shape[1]), dtype=np.float64)
    count = np.zeros(n_bins, dtype=np.int64)
    bins = np.floor((np.asarray(times, dtype=np.float64) + _EPSILON) / step).astype(np.int64)
    keep = (bins >= 0) & (bins < n_bins)
    np.add.at(out, bins[keep], values[keep])
    np.add.at(count, bins[keep], 1)
    mask = count > 0
    out[mask] /= count[mask][:, None]
    return out.astype(np.float32), mask


def overlap_matrix(segments: list[tuple[float, float]], step: float, n_bins: int) -> np.ndarray:
    """(n_bins, n_segments) seconds of each segment inside each bin."""
    matrix = np.zeros((n_bins, len(segments)), dtype=np.float64)
    for j, (start, end) in enumerate(segments):
        if end <= start:
            continue
        first = max(int(math.floor(start / step)), 0)
        last = min(int(math.ceil(end / step)), n_bins)
        for i in range(first, last):
            lo, hi = max(start, i * step), min(end, (i + 1) * step)
            if hi > lo:
                matrix[i, j] = hi - lo
    return matrix


def resample_to_grid(values: np.ndarray, duration: float, step: float) -> np.ndarray:
    """Spread `values`, evenly covering `duration` seconds, over grid bins (mean per bin).

    Used for annotations that give a score per frame or per shot without timestamps."""
    values = np.asarray(values, dtype=np.float64)
    n_bins = bin_count(duration, step)
    times = (np.arange(len(values)) + 0.5) / len(values) * duration
    bins = np.minimum((times / step).astype(np.int64), n_bins - 1)
    total = np.zeros(n_bins)
    count = np.zeros(n_bins)
    np.add.at(total, bins, values)
    np.add.at(count, bins, 1)
    out = np.zeros(n_bins)
    seen = count > 0
    out[seen] = total[seen] / count[seen]
    if not seen.all():  # fewer values than bins: carry the nearest earlier value forward
        last = out[np.argmax(seen)]  # bins before the first value take that first value
        for i in range(n_bins):
            if seen[i]:
                last = out[i]
            else:
                out[i] = last
    return out
