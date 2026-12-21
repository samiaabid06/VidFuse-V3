"""Extractors: real librosa audio features, OpenCLIP architecture with random weights (the
real weights need a download), speech wrapper with a fake model, text alignment."""

import json
import threading
import uuid
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("torch")

from app.core.config import get_settings  # noqa: E402
from app.media import ffmpeg, pipeline  # noqa: E402
from app.media.errors import Cancelled, MediaError  # noqa: E402
from app.ml import audio, speech, text, visual  # noqa: E402
from media_samples import run_ffmpeg, three_scenes, varied_clip  # noqa: E402

never = lambda: False  # noqa: E731


@pytest.fixture(scope="module")
def tools():
    return ffmpeg.find_tools(None)


def test_audio_features_follow_loudness_and_use_the_shared_grid(tmp_path, tools):
    video = varied_clip(tmp_path / "v.mp4")
    wav = tmp_path / "a.wav"
    ffmpeg.extract_audio(tools, video, wav, 16000, 60, never)
    feats, mask = audio.extract_audio_features(wav, 1.0, 12, never)
    assert feats.shape == (12, 5) and mask.all()
    quiet, loud = feats[1:5, 0].mean(), feats[7:11, 0].mean()
    assert loud > quiet + 10  # dB: 0.9 vs 0.03 amplitude is about 30 dB
    assert feats[7:11, 2].mean() > feats[1:5, 2].mean()  # higher tone, higher centroid
    assert not (tmp_path / "command.log").exists()


def test_audio_that_starts_late_keeps_its_place_on_the_video_timeline(tmp_path, tools):
    """The tone starts at second 2 of the video, so it must start at second 2 of the WAV:
    otherwise every transcript time, and every clip cut from it, is two seconds early."""
    video, wav = tmp_path / "late.mp4", tmp_path / "a.wav"
    run_ffmpeg("-f", "lavfi", "-i", "color=red:s=64x48:r=10:d=6",
               "-itsoffset", "2", "-f", "lavfi", "-i", "sine=f=800:d=4", "-map", "0:v", "-map", "1:a", video)
    ffmpeg.extract_audio(tools, video, wav, 16000, 60, never)
    feats, _mask = audio.extract_audio_features(wav, 1.0, 6, never)
    assert feats[:1, 0].max() < -80 and feats[3:5, 0].min() > -40


def test_silent_audio_is_real_data_and_short_audio_is_masked(tmp_path, tools):
    wav = tmp_path / "silent.wav"
    run_ffmpeg("-f", "lavfi", "-i", "anullsrc=r=16000:cl=mono", "-t", "3", wav)
    feats, mask = audio.extract_audio_features(wav, 1.0, 5, never)
    assert mask.tolist() == [True, True, True, False, False]
    assert feats[:3, 0].max() <= -100  # floor of the dB scale: silence, not a missing track
    tiny = tmp_path / "tiny.wav"
    run_ffmpeg("-f", "lavfi", "-i", "anullsrc=r=16000:cl=mono", "-t", "0.01", tiny)
    _, mask = audio.extract_audio_features(tiny, 1.0, 3, never)
    assert not mask.any()


def test_audio_extraction_reports_a_video_without_audio(tmp_path, tools):
    video = three_scenes(tmp_path / "mute.mp4", audio=False)
    with pytest.raises(MediaError, match="audio"):
        ffmpeg.extract_audio(tools, video, tmp_path / "a.wav", 16000, 60, never)
    assert not list(tmp_path.glob("command.*"))


def test_a_failed_render_is_logged_without_showing_server_paths(tmp_path, tools, caplog):
    broken = tmp_path / "broken.mp4"
    broken.write_bytes(b"not a video")
    with pytest.raises(MediaError) as error:
        ffmpeg.render_highlight(tools, broken, tmp_path / "highlight.mp4", [(0, 1)], True, 60, never)
    assert str(error.value) == "The highlight video could not be created."
    assert "broken.mp4" in caplog.text  # the cause is still available to the operator


def test_cancelling_stops_audio_features(tmp_path, tools):
    video = varied_clip(tmp_path / "v.mp4")
    wav = tmp_path / "a.wav"
    ffmpeg.extract_audio(tools, video, wav, 16000, 60, never)
    with pytest.raises(Cancelled):
        audio.extract_audio_features(wav, 1.0, 12, lambda: True)


def test_visual_features_from_saved_frames_with_an_openclip_model(tmp_path, tools):
    """Real OpenCLIP code path on real frames. Random weights: this proves shapes, masks and
    normalisation, not the quality of the pretrained embedding."""
    import open_clip

    settings = get_settings()
    video = three_scenes(tmp_path / "v.mp4", audio=False)
    media = tmp_path / "media"
    pipeline.process_video(tools, settings, video, media, lambda _s: None, never)

    def random_clip(_settings, device):
        model, _, pre = open_clip.create_model_and_transforms("ViT-B-32", pretrained=None, device=device)
        return model.eval(), pre

    feats, mask = visual.extract_visual(settings, media, 6, "cpu", never, loader=random_clip)
    assert feats.shape == (6, 512) and mask.all()
    assert np.allclose(np.linalg.norm(feats, axis=1), 1.0, atol=1e-4)
    # frames of the same colour look alike, different colours less so
    assert float(feats[0] @ feats[1]) > float(feats[0] @ feats[2])
    frames = json.loads((media / "frames.json").read_text())
    assert len(frames) == 6
    with pytest.raises(Cancelled):
        visual.extract_visual(settings, media, 6, "cpu", lambda: True, loader=random_clip)


def fake_whisper(segments, language="en", raises=None):
    class Model:
        def transcribe(self, path, **kwargs):
            assert kwargs["vad_filter"] is True
            if raises:
                raise raises
            return iter(segments), SimpleNamespace(language=language)
    return lambda settings, device: Model()


def seg(start, end, text, no_speech=0.01):
    return SimpleNamespace(start=start, end=end, text=text, no_speech_prob=no_speech)


def test_transcript_keeps_timestamps_and_drops_non_speech(tmp_path):
    loader = fake_whisper([seg(0.0, 2.0, " Hello world. "), seg(2.0, 3.0, "  "),
                           seg(3.0, 4.0, "ghost text", no_speech=0.95)])
    out = speech.transcribe(tmp_path / "a.wav", get_settings(), "cpu", never, loader=loader)
    assert out == {"status": "ok", "language": "en",
                   "segments": [{"start": 0.0, "end": 2.0, "text": "Hello world."}]}


def test_no_speech_and_failures_are_reported_honestly(tmp_path):
    none = speech.transcribe(tmp_path / "a.wav", get_settings(), "cpu", never, loader=fake_whisper([]))
    assert none["status"] == "no_speech" and none["segments"] == []
    broken = speech.transcribe(tmp_path / "a.wav", get_settings(), "cpu", never,
                               loader=fake_whisper([], raises=MemoryError()))
    assert broken["status"] == "failed" and broken["segments"] == [] and broken["error"] == "MemoryError"
    with pytest.raises(Cancelled):
        speech.transcribe(tmp_path / "a.wav", get_settings(), "cpu", lambda: True,
                          loader=fake_whisper([seg(0, 1, "x")]))


def test_text_is_aligned_by_overlap_and_silent_bins_are_masked():
    segments = [{"start": 0.0, "end": 2.0, "text": "a"}, {"start": 3.0, "end": 4.0, "text": "b"}]
    emb = np.array([[1.0, 0.0], [0.0, 1.0]], np.float32)
    out, mask = text.align_text(segments, emb, 1.0, 6)
    assert mask.tolist() == [True, True, False, True, False, False]
    assert out[0].tolist() == [1.0, 0.0] and out[3].tolist() == [0.0, 1.0]
    assert not out[2].any()
    half, _ = text.align_text([{"start": 0.5, "end": 1.5, "text": "x"}] + segments[1:2],
                              emb, 1.0, 2)
    assert np.allclose(np.linalg.norm(half[0]), 1.0)


def test_sentence_embedding_wrapper_normalises(monkeypatch):
    class Fake:
        def __init__(self, name, device): self.name = name
        def encode(self, texts, normalize_embeddings, show_progress_bar):
            assert normalize_embeddings is True
            return np.ones((len(texts), 3))

    import sentence_transformers
    monkeypatch.setattr(sentence_transformers, "SentenceTransformer", Fake)
    out = text.embed_texts(["a", "b"], "any-model", "cpu")
    assert out.shape == (2, 3) and out.dtype == np.float32


def test_model_download_problems_give_an_actionable_message(monkeypatch):
    """No internet on the first run is the most likely real-world failure."""
    import open_clip
    import sentence_transformers

    def offline(*_args, **_kwargs):
        raise RuntimeError("Failed to download weights from /secret/cache/path")

    monkeypatch.setattr(open_clip, "create_model_and_transforms", offline)
    monkeypatch.setattr(sentence_transformers, "SentenceTransformer", offline)
    with pytest.raises(MediaError, match="Retry analysis") as clip_error:
        visual.load_clip(get_settings(), "cpu")
    with pytest.raises(MediaError, match="Model downloads") as text_error:
        text.embed_texts(["x"], "model", "cpu")
    assert "secret" not in str(clip_error.value) + str(text_error.value)
