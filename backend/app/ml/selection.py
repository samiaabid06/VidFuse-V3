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


def _segment_vectors(segments, visual, visual_mask):
    """Mean unit visual embedding of each segment, or None where it has no frame."""
    vectors = []
    for a, b in segments:
        ok = visual_mask[a: b + 1]
        if not ok.any():
            vectors.append(None)
            continue
        v = visual[a: b + 1][ok].mean(0)
        vectors.append(v / max(float(np.linalg.norm(v)), 1e-9))
    return vectors


def _chosen_without_repeats(values, weights, capacity, vectors, threshold):
    """Knapsack that avoids picking near-duplicate segments: whenever two chosen segments look
    almost the same (cosine similarity above `threshold`), the lower-valued one is excluded
    and the choice is made again."""
    banned: set[int] = set()
    while True:
        allowed = [i for i in range(len(values)) if i not in banned]
        picked = [allowed[j] for j in knapsack(
            [values[i] for i in allowed], [weights[i] for i in allowed], capacity)]
        repeat = None
        for x in range(len(picked)):
            for y in range(x + 1, len(picked)):
                i, j = picked[x], picked[y]
                if vectors[i] is not None and vectors[j] is not None and \
                        float(vectors[i] @ vectors[j]) > threshold:
                    repeat = i if values[i] < values[j] else j
                    break
            if repeat is not None:
                break
        if repeat is None:
            return picked
        banned.add(repeat)


def select_clips(
    scores: np.ndarray, segments: list[tuple[int, int]], ratio: float, min_seconds: float,
    step: float, visual: np.ndarray | None = None, visual_mask: np.ndarray | None = None,
    redundancy_threshold: float = 0.97,
) -> list[tuple[int, int]]:
    """Choose segments that fit in `ratio` of the video and maximise total score; adjacent
    chosen segments are merged into one clip. Returns inclusive bin ranges in time order."""
    n_bins = len(scores)
    min_bins = min(max(int(np.ceil(min_seconds / step)), 1), n_bins)
    capacity = max(int(np.floor(ratio * n_bins)), min_bins)
    weights = [b - a + 1 for a, b in segments]
    values = [float(scores[a: b + 1].sum()) for a, b in segments]
    chosen = knapsack(values, weights, capacity)
    if visual is not None and visual_mask is not None and len(chosen) > 1:
        varied = _chosen_without_repeats(
            values, weights, capacity, _segment_vectors(segments, visual, visual_mask),
            redundancy_threshold)
        # A visually uniform video (for example one speaker, one shot) cannot avoid repeats:
        # keep the plain choice unless the varied one still fills most of the same length.
        if sum(weights[i] for i in varied) * 4 >= sum(weights[i] for i in chosen) * 3:
            chosen = varied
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



def align_clips_to_speech(
    clips: list[tuple[int, int]], speech_segments: list[dict],
    step: float, duration: float, max_adjustment: float = 2.0,
    max_total_seconds: float | None = None,
) -> list[tuple[int, int]]:
    """Snap clip edges to nearby Whisper segment boundaries without large expansions."""
    aligned = []
    for first, last in clips:
        start = first * step
        end = min((last + 1) * step, duration)

        starts_inside = [
            s for s in speech_segments
            if s["start"] < start < s["end"]
            and start - s["start"] <= max_adjustment
        ]
        ends_inside = [
            s for s in speech_segments
            if s["start"] < end < s["end"]
            and s["end"] - end <= max_adjustment
        ]

        if starts_inside:
            start = min(s["start"] for s in starts_inside)
        if ends_inside:
            end = max(s["end"] for s in ends_inside)

        first = max(0, int(np.floor(start / step)))
        last = min(int(np.ceil(duration / step)) - 1, int(np.ceil(end / step)) - 1)
        if last >= first:
            aligned.append((first, last))

    merged = []
    for first, last in sorted(aligned):
        if merged and first <= merged[-1][1] + 1:
            merged[-1] = (merged[-1][0], max(merged[-1][1], last))
        else:
            merged.append((first, last))
    if max_total_seconds is not None:
        aligned_duration = sum(
            end - start for start, end in clip_times(merged, step, duration)
        )
        if aligned_duration > max_total_seconds + 1e-6:
            return clips

    return merged


def clip_times(clips: list[tuple[int, int]], step: float, duration: float) -> list[tuple[float, float]]:
    return [(a * step, min((b + 1) * step, duration)) for a, b in clips]


# ---------- videos with speech ----------
# A fixed share of a short video is only a few seconds, too little for even its main points.
# When there is enough to say, a short highlight may grow up to these limits instead.
SHORT_HIGHLIGHT_SECONDS = 45.0
SHORT_HIGHLIGHT_SHARE = 0.5

_LEAD_IN, _LEAD_OUT = 0.15, 0.3  # seconds kept around speech, so words are not clipped
_BRIDGE_SECONDS = 1.0  # a shorter gap between two chosen clips is kept instead of cut out


def speech_budget(duration: float, ratio: float, min_seconds: float, key_seconds: float) -> float:
    """Highlight length in seconds: `ratio` of the video, or for a short video as much as its
    `key_seconds` of important speech need, within the short-highlight limits."""
    short = min(key_seconds, SHORT_HIGHLIGHT_SHARE * duration, SHORT_HIGHLIGHT_SECONDS)
    return min(max(ratio * duration, short, min_seconds), duration)


def scale_scores(scores: np.ndarray) -> np.ndarray:
    """Scores relative to this video, 0 to 1. A trained model's raw values can sit in a narrow
    band, so only their order and spacing within one video carry information."""
    low, high = np.percentile(scores, [5, 95])
    if high - low < 1e-6:
        return np.full(len(scores), 0.5)
    return np.clip((scores - low) / (high - low), 0, 1)


def _span_mean(values: np.ndarray, start: float, end: float, step: float) -> float:
    """Mean of a per-bin signal over a time span, weighted by seconds of overlap."""
    first, last = bins_of(start, end, step, len(values))
    weight = np.array([max(min(end, (i + 1) * step) - max(start, i * step), 0.0)
                       for i in range(first, last + 1)])
    return float(values[first:last + 1] @ weight / weight.sum()) if weight.sum() > 0 \
        else float(values[first])


def bins_of(start: float, end: float, step: float, n_bins: int) -> tuple[int, int]:
    """The inclusive range of grid bins that a time span touches."""
    first = min(int(start / step + 1e-9), n_bins - 1)
    return first, min(max(int(np.ceil(end / step - 1e-9)) - 1, first), n_bins - 1)


def merge_times(times: list[tuple[float, float]], gap: float) -> list[tuple[float, float]]:
    """Time-ordered clips, joined where they overlap or are less than `gap` seconds apart."""
    merged: list[tuple[float, float]] = []
    for start, end in sorted(times):
        if merged and start - merged[-1][1] <= gap:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def _silent_spans(sentences, duration, min_seconds, max_seconds):
    spans, position = [], 0.0
    for start, end in [*((s["start"], s["end"]) for s in sentences), (duration, duration)]:
        length = start - position
        if length >= min_seconds:
            parts = int(np.ceil(length / max_seconds))
            spans += [(position + k * length / parts, position + (k + 1) * length / parts)
                      for k in range(parts)]
        position = max(position, end)
    return spans


def select_spoken_moments(
    scores: np.ndarray, sentences: list[dict], content: np.ndarray, embeddings: np.ndarray,
    budget: float, min_seconds: float, max_seconds: float, step: float, duration: float,
) -> list[tuple[float, float]]:
    """Choose whole sentences (and footage without speech) for the highlight.

    `scores` are the multimodal bin scores and `content` how important each sentence is to the
    transcript. Both count: half each when someone speaks throughout, with the transcript
    counting less the less speech there is. Every part of the video is represented before any gets
    a second clip, a sentence next to a chosen one is slightly preferred, and one that repeats
    what was chosen is held back. Returns ordered, non-overlapping (start, end) seconds within
    `budget`; empty only when there is nothing to choose from."""
    valid = [i for i, s in enumerate(sentences)
             if 0 <= s["start"] < s["end"] <= duration + 1e-6 and np.isfinite(content[i])]
    sentences = [sentences[i] for i in valid]
    content, embeddings = np.asarray(content)[valid], np.asarray(embeddings)[valid]
    relative = scale_scores(scores)
    spoken = sum(s["end"] - s["start"] for s in sentences)
    text_weight = 0.5 * min(spoken / (0.5 * duration), 1.0)

    # Candidate clips: (start, end, value, sentence index or None).
    units = []
    for i, s in enumerate(sentences):
        before = sentences[i - 1]["end"] if i else 0.0
        after = sentences[i + 1]["start"] if i + 1 < len(sentences) else duration
        start = max(s["start"] - _LEAD_IN, min((before + s["start"]) / 2, s["start"]), 0.0)
        end = min(s["end"] + _LEAD_OUT, max((after + s["end"]) / 2, s["end"]), duration)
        value = text_weight * float(content[i]) + \
            (1 - text_weight) * _span_mean(relative, start, end, step)
        units.append((start, end, value, i))
    for start, end in _silent_spans(sentences, duration, min_seconds, max_seconds):
        units.append((start, end, (1 - text_weight) * _span_mean(relative, start, end, step), None))
    if not units:
        return []
    units.sort()

    n_parts = max(min(int(round(budget / 6)), len(units)), 1)
    part = [min(int((u[0] + u[1]) / 2 / duration * n_parts), n_parts - 1) for u in units]
    typical = float(np.median([u[2] for u in units]))
    # Clips that may stand for their part of the timeline. Speech qualifies by what is said, so a
    # low model score alone cannot remove, say, the introduction; silence needs a good score.
    worthy = {k for k, (_s, _e, value, i) in enumerate(units)
              if (value >= 0.75 * typical if i is None
                  else content[i] >= 0.5 * float(np.median(content)))}
    chosen: list[int] = []

    def clips_with(indices) -> list[tuple[float, float]]:
        return merge_times([units[i][:2] for i in indices], _BRIDGE_SECONDS)

    def gain(i: int) -> float:
        value = units[i][2]
        # Each part of the timeline first gets its best clip, if it has one worth showing. A
        # smaller bonus lets a few long, high-scoring sentences at one end use up the budget.
        if i in worthy and part[i] not in {part[j] for j in chosen}:
            value += 1.0
        if i - 1 in chosen or i + 1 in chosen:
            value += 0.05
        if units[i][3] is not None:
            repeated = max((float(embeddings[units[i][3]] @ embeddings[units[j][3]])
                            for j in chosen if units[j][3] is not None), default=0.0)
            value -= 0.8 * max(repeated - 0.5, 0.0)
        return value

    def length(clips) -> float:
        return sum(end - start for start, end in clips)

    waiting = set(range(len(units)))
    while waiting:
        best = max(sorted(waiting), key=gain)
        waiting.discard(best)
        if chosen and gain(best) < 0.5 * typical:
            break
        if length(clips_with([*chosen, best])) <= budget + 1e-6:
            chosen.append(best)

    if not chosen:  # every sentence is longer than the budget: open the best one
        start, end, *_ = max(units, key=lambda u: u[2])
        return [(start, min(start + budget, end))]

    # A clip of a second or so is hard to follow: add its better neighbour if that fits, and
    # otherwise leave it out, unless there is nothing else.
    for i in sorted(chosen):
        clip = next(c for c in clips_with(chosen) if c[0] <= units[i][0] and units[i][1] <= c[1])
        if clip[1] - clip[0] >= min_seconds:
            continue
        for j in sorted((j for j in (i - 1, i + 1) if 0 <= j < len(units) and j not in chosen),
                        key=lambda j: -units[j][2]):
            if length(clips_with([*chosen, j])) <= budget + 1e-6:
                chosen.append(j)
                break
    clips = clips_with(chosen)
    return [c for c in clips if c[1] - c[0] >= min_seconds] or clips


__all__ = ["bin_count", "build_segments", "clip_times", "knapsack", "select_clips",
           "select_spoken_moments", "speech_budget"]
