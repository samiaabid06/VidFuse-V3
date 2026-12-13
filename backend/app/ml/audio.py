"""Audio features per grid bin with librosa. A silent track is real data (low energy);
a missing track is handled by the caller with an all-False mask."""

from pathlib import Path

import numpy as np

from app.media.errors import CancelCheck, Cancelled
from app.ml.features import AUDIO_FEATURES, AUDIO_HOP_LENGTH, AUDIO_SAMPLE_RATE
from app.ml.grid import aggregate_mean

_FRAME_LENGTH = 1024


def extract_audio_features(
    wav: Path, step: float, n_bins: int, cancel: CancelCheck
) -> tuple[np.ndarray, np.ndarray]:
    import librosa

    samples, rate = librosa.load(str(wav), sr=AUDIO_SAMPLE_RATE, mono=True)
    if cancel():
        raise Cancelled
    if len(samples) < _FRAME_LENGTH:
        return np.zeros((n_bins, len(AUDIO_FEATURES)), np.float32), np.zeros(n_bins, bool)
    hop = AUDIO_HOP_LENGTH
    rms = librosa.feature.rms(y=samples, frame_length=_FRAME_LENGTH, hop_length=hop)[0]
    rms_db = 20 * np.log10(np.maximum(rms, 1e-6))
    onset = librosa.onset.onset_strength(y=samples, sr=rate, hop_length=hop)
    centroid = librosa.feature.spectral_centroid(
        y=samples, sr=rate, n_fft=_FRAME_LENGTH, hop_length=hop)[0]
    zcr = librosa.feature.zero_crossing_rate(
        samples, frame_length=_FRAME_LENGTH, hop_length=hop)[0]
    flatness = librosa.feature.spectral_flatness(
        y=samples, n_fft=_FRAME_LENGTH, hop_length=hop)[0]
    length = min(len(rms_db), len(onset), len(centroid), len(zcr), len(flatness))
    table = np.stack([rms_db, onset, centroid, zcr, flatness], axis=1)[:length]
    times = librosa.frames_to_time(np.arange(length), sr=rate, hop_length=hop)
    return aggregate_mean(times, table, step, n_bins)
