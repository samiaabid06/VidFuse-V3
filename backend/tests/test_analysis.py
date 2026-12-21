"""The whole analysis on real FFmpeg-made videos, then through the worker and the API."""

import json
import subprocess
import threading

import numpy as np
import pytest

pytest.importorskip("torch")

from sqlalchemy import select  # noqa: E402

from app import worker  # noqa: E402
from app.core.config import get_settings  # noqa: E402
from app.db.session import create_session_factory  # noqa: E402
from app.media import ffmpeg, pipeline  # noqa: E402
from app.ml import analysis, checkpoint  # noqa: E402
from app.models import VideoAnalysis  # noqa: E402
from ml_fakes import SPEECH, FakeModels  # noqa: E402
from media_samples import varied_clip  # noqa: E402
from test_uploads import sign_up, upload  # noqa: E402

never = lambda: False  # noqa: E731


@pytest.fixture(scope="module")
def clip(tmp_path_factory):
    return varied_clip(tmp_path_factory.mktemp("an") / "clip.mp4")


@pytest.fixture(scope="module")
def silent_clip(tmp_path_factory):
    return varied_clip(tmp_path_factory.mktemp("an2") / "mute.mp4", audio=False)


def media_for(video, folder, data_dir):
    settings = get_settings()
    tools = ffmpeg.find_tools(None)
    meta = pipeline.process_video(tools, settings, video, folder, lambda _s: None, never)
    return settings, tools, meta


def duration_of(path):
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                          "-of", "csv=p=0", str(path)], capture_output=True, text=True)
    return float(out.stdout)


def test_full_analysis_produces_real_outputs(tmp_path, data_dir, clip):
    settings, tools, meta = media_for(clip, tmp_path / "media", data_dir)
    stages = []
    result = analysis.run_analysis(
        settings=settings, tools=tools, video=clip, media_dir=tmp_path / "media", media=meta,
        out_dir=tmp_path / "out", on_stage=stages.append, cancel=never, models=FakeModels())
    out = tmp_path / "out"

    assert result["scoring_method"] == "heuristic" and result["transcript_status"] == "ok"
    assert "No trained model" in result["extractor"]["scoring_note"]
    assert stages[:3] == ["loading", "visual", "audio"] and stages[-1] == "saving"
    assert {"transcribe", "text", "scoring", "selection", "summary", "highlight"} <= set(stages)

    # the summary is made of real transcript sentences, in order
    sentences = [s["text"] for s in SPEECH]
    kept = [t for t in sentences if t in result["summary_text"]]
    assert result["summary_text"] == " ".join(kept) and kept
    assert json.loads((out / "transcript.json").read_text())["segments"] == SPEECH
    assert "[00:00] Welcome" in (out / "transcript.txt").read_text()

    # moments are inside the video, within the budget, with real keyframes and reasons
    moments = result["moments"]
    assert moments and all(0 <= m["start"] < m["end"] <= meta["duration_seconds"] for m in moments)
    total = sum(m["end"] - m["start"] for m in moments)
    budget = result["extractor"]["selection"]["budget_seconds"]
    assert total <= budget + 0.01 * len(moments)
    assert budget <= max(settings.summary_budget_ratio, 0.5) * meta["duration_seconds"]
    assert result["highlight_duration_seconds"] == pytest.approx(total, abs=0.01)
    assert all(m["reasons"] for m in moments)
    assert all((out / "keyframes" / f"{m['index']:02d}.jpg").stat().st_size > 100 for m in moments)
    assert all(0 <= m["score"] <= 1 for m in moments)
    assert moments == sorted(moments, key=lambda m: m["start"])

    # the highlight is a real video whose length matches the chosen clips
    assert duration_of(out / "highlight.mp4") == pytest.approx(total, abs=0.7)
    scores = json.loads((out / "scores.json").read_text())
    assert len(scores["scores"]) == 12 and scores["method"] == "heuristic"
    assert (out / "features.npz").is_file() and not (out / "audio.wav").exists()
    assert "Scoring: heuristic" in (out / "summary.txt").read_text()


def test_the_audio_signal_follows_the_real_loudness(tmp_path, data_dir, clip):
    """The clip is quiet for 6 s, then loud. The audio-energy component must show that."""
    settings, tools, meta = media_for(clip, tmp_path / "media", data_dir)
    analysis.run_analysis(
        settings=settings, tools=tools, video=clip, media_dir=tmp_path / "media", media=meta,
        out_dir=tmp_path / "out", on_stage=lambda _s: None, cancel=never, models=FakeModels())
    scores = json.loads((tmp_path / "out" / "scores.json").read_text())
    energy = np.array(scores["components"]["audio_energy"], dtype=float)
    assert energy[7:].min() > 0.9 and energy[:5].max() < 0.1
    assert scores["weights"]["audio_energy"] > 0


def test_video_without_audio_has_no_transcript_and_says_so(tmp_path, data_dir, silent_clip):
    settings, tools, meta = media_for(silent_clip, tmp_path / "media", data_dir)
    assert meta["has_audio"] is False
    result = analysis.run_analysis(
        settings=settings, tools=tools, video=silent_clip, media_dir=tmp_path / "media",
        media=meta, out_dir=tmp_path / "out", on_stage=lambda _s: None, cancel=never,
        models=FakeModels())
    assert result["transcript_status"] == "no_audio" and result["summary_text"] is None
    assert "no audio track" in result["summary_note"]
    assert result["moments"] and (tmp_path / "out" / "highlight.mp4").is_file()
    assert json.loads((tmp_path / "out" / "transcript.json").read_text())["segments"] == []


def test_speech_outside_the_video_says_why_there_is_no_summary(tmp_path, data_dir, clip):
    """Speech was recognised but at impossible times, so the summary must explain itself
    instead of coming back empty with no reason."""
    settings, tools, meta = media_for(clip, tmp_path / "media", data_dir)
    far_away = [{"start": 100.0, "end": 103.0, "text": "Spoken long after this video ends."}]
    result = analysis.run_analysis(
        settings=settings, tools=tools, video=clip, media_dir=tmp_path / "media", media=meta,
        out_dir=tmp_path / "out", on_stage=lambda _s: None, cancel=never,
        models=FakeModels(segments=far_away))
    assert result["transcript_status"] == "ok" and result["summary_text"] is None
    assert "no speech to summarise" in result["summary_note"]
    assert result["moments"] and (tmp_path / "out" / "highlight.mp4").is_file()


def test_the_summary_does_not_depend_on_the_highlight(tmp_path, data_dir, clip, monkeypatch):
    settings, tools, meta = media_for(clip, tmp_path / "media", data_dir)
    monkeypatch.setattr(analysis.selection, "select_spoken_moments", lambda *a, **k: [(9.5, 11.5)])
    result = analysis.run_analysis(
        settings=settings, tools=tools, video=clip, media_dir=tmp_path / "media", media=meta,
        out_dir=tmp_path / "out", on_stage=lambda _s: None, cancel=never, models=FakeModels())
    assert SPEECH[0]["text"] in result["summary_text"]  # not in the only clip that was kept
    assert [(m["start"], m["end"]) for m in result["moments"]] == [(9.5, 11.5)]


def test_a_last_line_that_ends_after_the_video_is_clamped(tmp_path, data_dir, clip):
    settings, tools, meta = media_for(clip, tmp_path / "media", data_dir)
    late = [{"start": 8.0, "end": 12.6, "text": "The last sentence is cut by the end of the file."}]
    result = analysis.run_analysis(
        settings=settings, tools=tools, video=clip, media_dir=tmp_path / "media", media=meta,
        out_dir=tmp_path / "out", on_stage=lambda _s: None, cancel=never,
        models=FakeModels(segments=late))
    assert result["summary_text"] == late[0]["text"]
    assert max(m["end"] for m in result["moments"]) <= round(meta["duration_seconds"], 2)


def test_video_with_audio_but_no_speech(tmp_path, data_dir, clip):
    settings, tools, meta = media_for(clip, tmp_path / "media", data_dir)
    result = analysis.run_analysis(
        settings=settings, tools=tools, video=clip, media_dir=tmp_path / "media", media=meta,
        out_dir=tmp_path / "out", on_stage=lambda _s: None, cancel=never,
        models=FakeModels(segments=[]))
    assert result["transcript_status"] == "no_speech" and result["summary_text"] is None
    assert "No speech" in result["summary_note"] and result["moments"]


def test_speech_model_failure_is_a_warning_and_the_rest_still_runs(tmp_path, data_dir, clip):
    settings, tools, meta = media_for(clip, tmp_path / "media", data_dir)
    result = analysis.run_analysis(
        settings=settings, tools=tools, video=clip, media_dir=tmp_path / "media", media=meta,
        out_dir=tmp_path / "out", on_stage=lambda _s: None, cancel=never,
        models=FakeModels(fail_speech=True))
    assert result["transcript_status"] == "failed" and result["summary_text"] is None
    assert any("Speech recognition failed" in w for w in result["warnings"])
    assert result["moments"] and (tmp_path / "out" / "highlight.mp4").is_file()


def test_a_trained_checkpoint_is_used_when_it_matches(tmp_path, data_dir, clip, monkeypatch):
    from app.ml.model import ModelConfig, TemporalFusionModel
    import torch

    settings, tools, meta = media_for(clip, tmp_path / "media", data_dir)
    models = FakeModels()
    torch.manual_seed(0)
    model = TemporalFusionModel(ModelConfig(6, 5, 16, hidden=16, layers=1, heads=2))
    norm = checkpoint.Normalizer(np.zeros(5, np.float32), np.ones(5, np.float32))
    from app.ml import features
    sig = features.signature(settings, models.versions())
    path = tmp_path / "vidfuse.pt"
    checkpoint.save_checkpoint(path, model, norm, sig, {"config": {}}, {"model": {"f_score_mean": 0.4}},
                               {}, None)
    monkeypatch.setattr(settings, "checkpoint_path", str(path))
    result = analysis.run_analysis(
        settings=settings, tools=tools, video=clip, media_dir=tmp_path / "media", media=meta,
        out_dir=tmp_path / "out", on_stage=lambda _s: None, cancel=never, models=models)
    assert result["scoring_method"] == "model"
    assert result["extractor"]["model"]["evaluation"]["model"]["f_score_mean"] == 0.4
    assert {r["signal"] for m in result["moments"] for r in m["reasons"]} <= {"visual", "audio", "text"}


def test_a_checkpoint_from_other_extractors_stops_the_analysis(tmp_path, data_dir, clip, monkeypatch):
    from app.ml.model import ModelConfig, TemporalFusionModel

    settings, tools, meta = media_for(clip, tmp_path / "media", data_dir)
    model = TemporalFusionModel(ModelConfig(6, 5, 16, hidden=16, layers=1, heads=2))
    norm = checkpoint.Normalizer(np.zeros(5, np.float32), np.ones(5, np.float32))
    path = tmp_path / "old.pt"
    checkpoint.save_checkpoint(path, model, norm, {"format": 1, "clip_model": "other"}, {}, None, {}, None)
    monkeypatch.setattr(settings, "checkpoint_path", str(path))
    with pytest.raises(Exception, match="different feature extractors"):
        analysis.run_analysis(
            settings=settings, tools=tools, video=clip, media_dir=tmp_path / "media", media=meta,
            out_dir=tmp_path / "out", on_stage=lambda _s: None, cancel=never, models=FakeModels())


@pytest.mark.parametrize("answer", [
    lambda fs, drop=None: np.full(fs.n_bins, np.nan),
    lambda fs, drop=None: np.zeros(fs.n_bins + 1),
    lambda fs, drop=None: (_ for _ in ()).throw(RuntimeError("CUDA out of memory")),
])
def test_a_model_that_cannot_score_is_never_reported_as_the_trained_model(
    tmp_path, data_dir, clip, monkeypatch, answer
):
    from types import SimpleNamespace

    settings, tools, meta = media_for(clip, tmp_path / "media", data_dir)
    path = tmp_path / "vidfuse.pt"
    path.write_bytes(b"present")
    monkeypatch.setattr(settings, "checkpoint_path", str(path))
    loaded = SimpleNamespace(predictor=lambda: answer,
                             info={"training": {}, "evaluation": None, "code_commit": None})
    result = analysis.run_analysis(
        settings=settings, tools=tools, video=clip, media_dir=tmp_path / "media", media=meta,
        out_dir=tmp_path / "out", on_stage=lambda _s: None, cancel=never, models=FakeModels(),
        predictor_loader=lambda *_a: loaded)
    assert result["scoring_method"] == "heuristic" and result["extractor"]["model"] is None
    assert "could not score this video" in result["extractor"]["scoring_note"]
    assert any("heuristic was used instead" in w for w in result["warnings"])
    assert json.loads((tmp_path / "out" / "scores.json").read_text())["method"] == "heuristic"


def test_cancellation_stops_the_analysis(tmp_path, data_dir, clip):
    from app.media.errors import Cancelled

    settings, tools, meta = media_for(clip, tmp_path / "media", data_dir)
    calls = iter(range(1000))
    with pytest.raises(Cancelled):
        analysis.run_analysis(
            settings=settings, tools=tools, video=clip, media_dir=tmp_path / "media", media=meta,
            out_dir=tmp_path / "out", on_stage=lambda _s: None,
            cancel=lambda: next(calls) > 3, models=FakeModels())


# ---------- through the worker and the API ----------

@pytest.fixture
def sessions(client, test_engine):
    return create_session_factory(test_engine)


def run_media(sessions):
    settings = get_settings()
    tools = worker.check_setup(sessions, settings)
    return worker.run_next_job(sessions, settings, tools, "w1", threading.Event())


def run_analysis_job(sessions, models, worker_id="w1", stop=None):
    settings = get_settings()
    tools = worker.check_setup(sessions, settings)
    return worker.run_next_analysis(sessions, settings, tools, worker_id, stop or threading.Event(), models)


@pytest.fixture
def uploaded(client, data_dir, clip, monkeypatch):
    monkeypatch.setattr(get_settings(), "max_video_size_mb", 5)
    headers = sign_up(client)
    job = upload(client, headers, body=clip.read_bytes()).json()
    return headers, job["id"], job["video"]["id"]


def test_media_completion_queues_the_analysis_and_the_states_stay_distinct(client, sessions, uploaded):
    headers, job_id, _vid = uploaded
    assert client.get(f"/api/v1/jobs/{job_id}/analysis", headers=headers).status_code == 409
    run_media(sessions)
    job = client.get(f"/api/v1/jobs/{job_id}", headers=headers).json()
    assert job["status"] == "completed"  # media processing is done...
    assert job["analysis"]["status"] == "queued"  # ...the AI analysis is not
    body = client.get(f"/api/v1/jobs/{job_id}/analysis", headers=headers).json()
    assert body["status"] == "queued" and body["moments"] == [] and body["summary_text"] is None
    assert client.get(f"/api/v1/jobs/{job_id}/analysis/transcript", headers=headers).status_code == 409


def test_worker_runs_the_analysis_and_the_api_serves_results(client, sessions, data_dir, uploaded):
    headers, job_id, vid = uploaded
    run_media(sessions)
    assert run_analysis_job(sessions, FakeModels()) == vid
    assert run_analysis_job(sessions, FakeModels()) is None

    job = client.get(f"/api/v1/jobs/{job_id}", headers=headers).json()
    assert job["status"] == "completed" and job["analysis"]["status"] == "completed"
    body = client.get(f"/api/v1/jobs/{job_id}/analysis", headers=headers)
    result = body.json()
    assert result["scoring_method"] == "heuristic" and result["has_highlight"] is True
    assert result["transcript_status"] == "ok" and result["summary_text"] and result["moments"]
    assert str(data_dir) not in body.text and "artifacts" not in body.text

    transcript = client.get(f"/api/v1/jobs/{job_id}/analysis/transcript", headers=headers).json()
    assert transcript["segments"] == SPEECH and transcript["language"] == "en"

    token = client.post(f"/api/v1/videos/{vid}/access-token", headers=headers).json()["token"]
    highlight = client.get(f"/api/v1/videos/{vid}/highlight?token={token}")
    assert highlight.status_code == 200 and highlight.content[4:8] == b"ftyp"
    seek = client.get(f"/api/v1/videos/{vid}/highlight?token={token}", headers={"Range": "bytes=0-99"})
    assert seek.status_code == 206 and len(seek.content) == 100
    assert client.get(f"/api/v1/videos/{vid}/keyframes/0?token={token}").content[:2] == b"\xff\xd8"
    assert client.get(f"/api/v1/videos/{vid}/keyframes/99?token={token}").status_code == 404
    for kind, start in (("transcript", b"[00:00]"), ("summary", b"VIDEO SUMMARY")):
        download = client.get(f"/api/v1/videos/{vid}/download/{kind}?token={token}")
        assert download.content.startswith(start)
        assert "attachment" in download.headers["content-disposition"]
    mp4 = client.get(f"/api/v1/videos/{vid}/download/highlight?token={token}")
    assert mp4.headers["content-disposition"].endswith('-highlight.mp4"')
    assert client.get(f"/api/v1/videos/{vid}/download/bogus?token={token}").status_code == 422


def test_analysis_results_are_private(client, sessions, uploaded):
    headers, job_id, vid = uploaded
    run_media(sessions)
    run_analysis_job(sessions, FakeModels())
    bob = sign_up(client, "bob@example.com")
    base = f"/api/v1/jobs/{job_id}/analysis"
    for method, url in (("get", base), ("get", base + "/transcript"), ("post", base + "/retry")):
        assert getattr(client, method)(url, headers=bob).status_code == 404
        assert getattr(client, method)(url).status_code == 401
    for path in ("highlight", "keyframes/0", "download/summary", "download/transcript"):
        assert client.get(f"/api/v1/videos/{vid}/{path}", headers=bob).status_code == 404
    assert client.get(f"/api/v1/videos/{vid}/highlight").status_code == 401


def test_failed_analysis_is_visible_and_can_be_retried(client, sessions, data_dir, uploaded):
    headers, job_id, _vid = uploaded
    run_media(sessions)

    class Broken(FakeModels):
        def visual(self, *args):
            from app.media.errors import MediaError
            raise MediaError("Could not embed the frames.")

    run_analysis_job(sessions, Broken())
    job = client.get(f"/api/v1/jobs/{job_id}", headers=headers).json()
    assert job["status"] == "completed"  # media still fine
    assert job["analysis"]["status"] == "failed" and job["analysis"]["stage"] == "visual"
    assert job["analysis"]["error_message"] == "Could not embed the frames."
    assert not list((data_dir / "processed").rglob(".analysis-tmp-*"))
    assert not list((data_dir / "processed").rglob("analysis"))

    assert client.post(f"/api/v1/jobs/{job_id}/analysis/retry", headers=headers).json()["analysis"]["status"] == "queued"
    assert client.post(f"/api/v1/jobs/{job_id}/analysis/retry", headers=headers).status_code == 409
    run_analysis_job(sessions, FakeModels())
    assert client.get(f"/api/v1/jobs/{job_id}/analysis", headers=headers).json()["status"] == "completed"
    assert client.post(f"/api/v1/jobs/{job_id}/analysis/retry", headers=headers).status_code == 409


def test_unexpected_errors_are_retried_then_fail_without_leaking_paths(client, sessions, uploaded):
    headers, job_id, _vid = uploaded
    run_media(sessions)

    class Crashing(FakeModels):
        def audio(self, *args):
            raise OSError(28, "No space left on device", "/secret/path")

    for attempt, status in ((1, "queued"), (2, "queued"), (3, "failed")):
        run_analysis_job(sessions, Crashing())
        a = client.get(f"/api/v1/jobs/{job_id}", headers=headers).json()["analysis"]
        assert a["status"] == status and a["error_message"] == "Analysis error: No space left on device."


def test_stopping_the_worker_queues_the_analysis_again(client, sessions, db_session, uploaded):
    headers, job_id, vid = uploaded
    run_media(sessions)
    stop = threading.Event()
    stop.set()
    run_analysis_job(sessions, FakeModels(), stop=stop)
    row = db_session.scalar(select(VideoAnalysis))
    db_session.refresh(row)
    assert (row.status, row.attempts) == ("queued", 0)


def test_deleting_during_analysis_leaves_nothing_behind(client, sessions, db_session, data_dir, uploaded):
    headers, job_id, vid = uploaded
    run_media(sessions)

    class DeletesMidway(FakeModels):
        def visual(self, *args):
            assert client.delete(f"/api/v1/videos/{vid}", headers=headers).status_code == 204
            return super().visual(*args)

    run_analysis_job(sessions, DeletesMidway())
    db_session.expire_all()
    assert db_session.scalar(select(VideoAnalysis)) is None
    assert [p for p in data_dir.rglob("*") if p.is_file()] == []


def test_capabilities_endpoint(client, data_dir):
    headers = sign_up(client)
    body = client.get("/api/v1/analysis/capabilities", headers=headers).json()
    assert body["enabled"] is True and body["libraries_installed"] is True
    assert body["missing_libraries"] == [] and body["trained_checkpoint"] is False
    assert client.get("/api/v1/analysis/capabilities").status_code == 401
