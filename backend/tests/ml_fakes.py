"""Test-only stand-ins for the two models whose weights need a download (speech recognition
and sentence embeddings), plus a cheap visual embedder. They are used ONLY in tests, to
exercise the pipeline logic. The real audio features (librosa) and frame files are used."""

import json
import zlib

import numpy as np

from app.ml import audio, text

TEXT_DIM = 16
SPEECH = [
    {"start": 0.5, "end": 3.0, "text": "Welcome to the tour of the lighthouse today."},
    {"start": 3.5, "end": 6.0, "text": "The lighthouse keeper explains how the great lamp works."},
    {"start": 6.5, "end": 9.0, "text": "Ships rely on the lamp to avoid the rocks at night."},
    {"start": 9.5, "end": 11.5, "text": "Thanks for watching this lighthouse tour."},
]


def hash_embedding(sentence: str) -> np.ndarray:
    vector = np.zeros(TEXT_DIM, np.float32)
    for word in sentence.lower().split():
        vector[zlib.crc32(word.encode()) % TEXT_DIM] += 1
    return vector / max(np.linalg.norm(vector), 1e-9)


class FakeModels:
    def __init__(self, segments=SPEECH, speech_status="ok", fail_speech=False):
        self.segments, self.speech_status, self.fail_speech = segments, speech_status, fail_speech

    def visual(self, settings, media_dir, n_bins, device, cancel):
        import cv2

        frames = json.loads((media_dir / "frames.json").read_text())
        out, mask = np.zeros((n_bins, 6), np.float32), np.zeros(n_bins, bool)
        for i, frame in enumerate(frames[:n_bins]):
            bgr = cv2.imread(str(media_dir / frame["file"])).reshape(-1, 3).mean(0)
            vector = np.concatenate([bgr, 255 - bgr]).astype(np.float32)
            out[i], mask[i] = vector / np.linalg.norm(vector), True
        return out, mask

    def audio(self, wav, step, n_bins, cancel):
        return audio.extract_audio_features(wav, step, n_bins, cancel)

    def speech(self, wav, settings, device, cancel):
        if self.fail_speech:
            return {"status": "failed", "language": None, "segments": [], "error": "RuntimeError"}
        if not self.segments:
            return {"status": "no_speech", "language": None, "segments": []}
        return {"status": "ok", "language": "en", "segments": list(self.segments)}

    def embed(self, segments, settings, device):
        return np.stack([hash_embedding(s["text"]) for s in segments])

    def align(self, segments, embeddings, step, n_bins):
        return text.align_text(segments, embeddings, step, n_bins)

    def text_dim_zeros(self, settings, n_bins):
        return np.zeros((n_bins, TEXT_DIM), np.float32), np.zeros(n_bins, bool)

    def versions(self):
        return {"test": "fake-models"}
