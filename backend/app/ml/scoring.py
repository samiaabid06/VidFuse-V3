"""Importance of every time bin.

Two scorers share one result type:
  * `model_scores`     a trained checkpoint (app/ml/model.py), explained by modality occlusion;
  * `heuristic_scores` an UNSUPERVISED combination of real features, used when no trained
                       checkpoint exists. It is not a trained model and is labelled as such.
Neither invents data: signals whose modality is missing are left out, never zero-filled.
"""

from dataclasses import dataclass, field

import numpy as np

from app.ml.features import FeatureSet

LABELS = {
    "visual_representativeness": "Frame is typical of the whole video",
    "visual_change": "Strong visual change",
    "audio_energy": "Loud audio",
    "audio_events": "Sound onsets (sudden audio events)",
    "speech_activity": "Speech is being spoken",
    "text_centrality": "Speech about the video's main topics",
    "visual": "Visual content",
    "audio": "Audio",
    "text": "Spoken content",
}

# Fixed definition of the unsupervised method (recorded in every result, not a tuning knob).
HEURISTIC_WEIGHTS = {
    "visual_representativeness": 0.25, "visual_change": 0.15, "audio_energy": 0.20,
    "audio_events": 0.10, "speech_activity": 0.10, "text_centrality": 0.20,
}
SMOOTHING_BINS = 3


class InvalidScoresError(ValueError):
    """The model returned something that is not one finite score per time bin."""


@dataclass
class ScoreResult:
    method: str  # "heuristic" or "model"
    scores: np.ndarray  # (n_bins,) in [0, 1]
    # name -> (n_bins,) in [0, 1], NaN where the signal is unavailable
    components: dict[str, np.ndarray]
    weights: dict[str, float] = field(default_factory=dict)  # heuristic only
    note: str = ""
    # model only: signed change per bin when a modality is masked. `components` keeps only the
    # positive part; averaging that over a clip would hide where a modality lowered the score.
    effects: dict[str, np.ndarray] = field(default_factory=dict)


def _unit(x: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Scale to [0, 1] using the 5th to 95th percentile of the valid bins.

    A constant signal says nothing about which moment matters, so it becomes all-NaN."""
    out = np.full(len(x), np.nan)
    if valid.sum() < 2:
        return out
    lo, hi = np.percentile(x[valid], [5, 95])
    if hi - lo < 1e-9:
        return out
    out[valid] = np.clip((x[valid] - lo) / (hi - lo), 0, 1)
    return out


def _cosine(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    na = np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1)
    return (a * b).sum(-1) / np.maximum(na, 1e-9)


def _smooth(x: np.ndarray, width: int) -> np.ndarray:
    if width <= 1:
        return x
    out = np.full(len(x), np.nan)
    half = width // 2
    for i in range(len(x)):
        window = x[max(i - half, 0): i + half + 1]
        if np.isfinite(window).any():
            out[i] = np.nanmean(window)
    return out


def heuristic_components(fs: FeatureSet, speech_coverage: np.ndarray) -> dict[str, np.ndarray]:
    n = fs.n_bins
    parts: dict[str, np.ndarray] = {}
    if fs.visual_mask.any():
        v = fs.visual
        centroid = v[fs.visual_mask].mean(0, keepdims=True)
        parts["visual_representativeness"] = _unit(_cosine(v, centroid), fs.visual_mask)
        change = np.zeros(n)
        valid = np.zeros(n, dtype=bool)
        for i in range(1, n):
            if fs.visual_mask[i] and fs.visual_mask[i - 1]:
                change[i] = 1 - _cosine(v[i], v[i - 1])
                valid[i] = True
        if n > 1 and valid[1]:
            change[0], valid[0] = change[1], True
        parts["visual_change"] = _unit(change, valid)
    if fs.audio_mask.any():
        parts["audio_energy"] = _unit(fs.audio[:, 0], fs.audio_mask)
        parts["audio_events"] = _unit(fs.audio[:, 1], fs.audio_mask)
    if speech_coverage is not None and (speech_coverage > 0).any():
        parts["speech_activity"] = np.clip(speech_coverage, 0, 1)
    if fs.text_mask.any():
        t = fs.text
        centroid = t[fs.text_mask].mean(0, keepdims=True)
        parts["text_centrality"] = _unit(_cosine(t, centroid), fs.text_mask)
    return {k: v for k, v in parts.items() if np.isfinite(v).any()}


def heuristic_scores(
    fs: FeatureSet, speech_coverage: np.ndarray,
    reason: str = "No trained model checkpoint was available.",
) -> ScoreResult:
    parts = heuristic_components(fs, speech_coverage)
    n = fs.n_bins
    total, weight = np.zeros(n), np.zeros(n)
    for name, values in parts.items():
        ok = np.isfinite(values)
        total[ok] += HEURISTIC_WEIGHTS[name] * values[ok]
        weight[ok] += HEURISTIC_WEIGHTS[name]
    raw = np.full(n, np.nan)
    raw[weight > 0] = total[weight > 0] / weight[weight > 0]
    smooth = _smooth(raw, SMOOTHING_BINS)
    valid = np.isfinite(smooth)
    scores = np.zeros(n)
    unit = _unit(smooth, valid)
    scores[valid] = np.where(np.isfinite(unit[valid]), unit[valid], 0.0)
    return ScoreResult(
        "heuristic", scores, parts, dict(HEURISTIC_WEIGHTS),
        "Unsupervised: a weighted mix of real visual, audio and speech signals. "
        + reason,
    )


def model_scores(fs: FeatureSet, predictor) -> ScoreResult:
    """Scores from a trained checkpoint. `predictor(fs, drop=None)` returns (n_bins,) scores
    in [0, 1]; components are how much the score falls when one modality is masked out."""
    def scores(drop: str | None = None) -> np.ndarray:
        values = np.asarray(predictor(fs, drop=drop))
        if values.shape != (fs.n_bins,) or not np.isfinite(values).all():
            raise InvalidScoresError("the model did not return one finite score per time bin")
        return values

    base = scores()
    components, effects = {}, {}
    for name, mask in (("visual", fs.visual_mask), ("audio", fs.audio_mask),
                       ("text", fs.text_mask)):
        if mask.any():
            effect = (base - scores(drop=name)).astype(float)
            effect[~mask] = np.nan
            effects[name] = effect
            components[name] = np.clip(effect, 0, 1)
    return ScoreResult(
        "model", np.clip(base, 0, 1), components, {},
        "Scores from the trained checkpoint. Reasons show how much the score drops when "
        "that modality is masked out.",
        effects,
    )


def explain(result: ScoreResult, b0: int, b1: int, limit: int = 3) -> list[dict]:
    """Why bins b0..b1 (inclusive) scored high: the strongest signals, as 0..1 values."""
    rows = []
    for name, values in (result.effects or result.components).items():
        window = values[b0: b1 + 1]
        if np.isfinite(window).any():
            level = max(float(np.nanmean(window)), 0.0)
            weight = result.weights.get(name, 1.0)
            rows.append((name, level * (weight if result.method == "heuristic" else 1.0), level))
    rows.sort(key=lambda r: r[1], reverse=True)
    total = sum(r[1] for r in rows) or 1.0
    return [
        {"signal": name, "label": LABELS[name], "value": round(share / total, 3)}
        for name, share, level in rows[:limit] if level > 0.05
    ]
