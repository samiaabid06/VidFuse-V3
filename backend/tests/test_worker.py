"""Job lifecycle with the real pipeline, ownership of results, and the running processes."""

import json
import os
import socket
import subprocess
import sys
import threading
import time
from datetime import timedelta
from pathlib import Path

import httpx
import pytest
from sqlalchemy import select, update

from app import worker
from app.core.config import get_settings
from app.db.session import create_session_factory
from app.media import pipeline, promote
from app.media.errors import Cancelled, MediaError
from app.models import Job, VideoMedia
from app.models.user import utc_now
from app.services import job_service, worker_status
from media_samples import damaged_middle, three_scenes
from test_uploads import sign_up, stored_files, upload

BACKEND_DIR = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def clip(tmp_path_factory):
    return three_scenes(tmp_path_factory.mktemp("worker") / "clip.mp4", audio=False).read_bytes()


@pytest.fixture
def sessions(client, test_engine):
    return create_session_factory(test_engine)


def queue(client, headers, body):
    response = upload(client, headers, body=body)
    assert response.status_code == 201, response.text
    return response.json()["id"]


def run_one(sessions, stop=None, worker_id="w1"):
    settings = get_settings()
    tools = worker.check_setup(sessions, settings)
    return worker.run_next_job(sessions, settings, tools, worker_id, stop or threading.Event())


def result_files(data_dir):
    return [p for p in (data_dir / "processed").rglob("*") if p.is_file()]


def originals(data_dir):
    return [p for p in stored_files(data_dir) if "uploads" in p.parts]


def test_queued_job_is_processed_and_results_are_private(client, sessions, data_dir, clip):
    alice, bob = sign_up(client), sign_up(client, "bob@example.com")
    job_id = queue(client, alice, clip)
    media_url = f"/api/v1/jobs/{job_id}/media"
    assert client.get(media_url, headers=alice).status_code == 409  # not processed yet

    assert run_one(sessions) == job_id
    assert run_one(sessions) is None  # nothing left

    job = client.get(f"/api/v1/jobs/{job_id}", headers=alice).json()
    assert (job["status"], job["stage"], job["error_message"], job["attempts"]) == ("completed", None, None, 1)
    assert job["finished_at"]

    response = client.get(media_url, headers=alice)
    media = response.json()
    assert (media["width"], media["frame_count"], media["scene_count"]) == (160, 60, 3)
    assert [f["time"] for f in media["frames"]] == [0, 1, 2, 3, 4, 5]
    assert str(data_dir) not in response.text and "processed/" not in response.text

    assert client.get(media_url, headers=bob).status_code == 404
    assert client.get(media_url).status_code == 401

    assert len(originals(data_dir)) == 1 and originals(data_dir)[0].read_bytes() == clip
    assert len([p for p in result_files(data_dir) if p.suffix == ".jpg"]) == 6
    assert not list((data_dir / "processed").rglob(".tmp-*"))


def test_stage_is_visible_while_processing(client, sessions, clip, monkeypatch):
    headers = sign_up(client)
    job_id = queue(client, headers, clip)
    seen = []
    real = pipeline.scenes.detect_scenes

    def observe(*args):
        job = client.get(f"/api/v1/jobs/{job_id}", headers=headers).json()
        seen.append((job["status"], job["stage"]))
        return real(*args)

    monkeypatch.setattr(pipeline.scenes, "detect_scenes", observe)
    run_one(sessions)
    assert seen == [("processing", "scenes")]


def test_bad_video_fails_once_keeps_the_original_and_can_be_retried(
    client, sessions, data_dir, tmp_path
):
    headers = sign_up(client)
    job_id = queue(client, headers, damaged_middle(tmp_path / "bad.mp4").read_bytes())
    run_one(sessions)

    job = client.get(f"/api/v1/jobs/{job_id}", headers=headers).json()
    assert (job["status"], job["stage"], job["attempts"]) == ("failed", "frames", 1)
    assert job["error_message"] and str(data_dir) not in job["error_message"]
    assert len(originals(data_dir)) == 1 and result_files(data_dir) == []

    assert client.post(f"/api/v1/jobs/{job_id}/retry", headers=headers).json()["status"] == "queued"
    run_one(sessions)
    assert client.get(f"/api/v1/jobs/{job_id}", headers=headers).json()["status"] == "failed"


def test_a_brief_lock_on_the_results_folder_does_not_lose_a_finished_job(
    client, sessions, data_dir, clip, monkeypatch
):
    """Windows refuses to rename a folder while a handle inside it is still open, which can
    outlast the work by a few milliseconds. The finished run must survive that."""
    headers = sign_up(client)
    job_id = queue(client, headers, clip)
    real, blocked = os.replace, []

    def locked_at_first(source, target):
        # os.replace is a global name: hold only this job's results folder, and let every
        # other rename in the process through untouched.
        if len(blocked) < 3 and Path(source).name.startswith(".tmp-"):
            blocked.append(source)
            raise PermissionError(5, "Access is denied", str(source))
        return real(source, target)

    monkeypatch.setattr(promote, "RETRY_DELAYS", (0.01, 0.01, 0.01, 0.01))
    monkeypatch.setattr(promote.os, "replace", locked_at_first)
    assert run_one(sessions) == job_id

    job = client.get(f"/api/v1/jobs/{job_id}", headers=headers).json()
    assert (job["status"], job["attempts"], job["error_message"]) == ("completed", 1, None)
    assert len(blocked) == 3  # the rename really was refused before it went through
    assert len([p for p in result_files(data_dir) if p.suffix == ".jpg"]) == 6
    assert not list((data_dir / "processed").rglob(".tmp-*"))


def test_a_lasting_lock_is_reported_and_retried_without_leaking_paths(
    client, sessions, data_dir, clip, monkeypatch
):
    """A lock that never clears is a real failure: it is retried, then reported, and the
    internal folder name never reaches the owner."""
    headers = sign_up(client)
    job_id = queue(client, headers, clip)

    real = os.replace

    def always_locked(source, target):
        # Only the results folder is held: os.replace is a global name, and everything else
        # in the process must keep working while this test runs.
        if Path(source).name.startswith(".tmp-"):
            raise PermissionError(5, "Access is denied", str(source))
        return real(source, target)

    monkeypatch.setattr(promote, "RETRY_DELAYS", (0.01, 0.01))
    monkeypatch.setattr(promote.os, "replace", always_locked)
    for attempt, status in [(1, "queued"), (2, "queued"), (3, "failed")]:
        run_one(sessions)
        job = client.get(f"/api/v1/jobs/{job_id}", headers=headers).json()
        assert (job["attempts"], job["status"], job["stage"]) == (attempt, status, "saving")
        assert job["error_message"] == "Processing error: Access is denied."
        assert str(data_dir) not in job["error_message"]
        assert result_files(data_dir) == []  # a partial run is never kept
    assert len(originals(data_dir)) == 1


def test_promoting_a_folder_keeps_the_previous_results_if_it_cannot_be_done(tmp_path, monkeypatch):
    """Nothing is deleted until the new folder is in place."""
    final, staging = tmp_path / "analysis", tmp_path / ".tmp"
    final.mkdir()
    (final / "old.txt").write_text("previous")
    staging.mkdir()
    (staging / "new.txt").write_text("fresh")

    real = os.replace

    def refuse_the_new_folder(source, target):
        if Path(source) == staging:
            raise PermissionError(5, "Access is denied", str(source))
        return real(source, target)  # moving the old folder aside, and back again

    monkeypatch.setattr(promote, "RETRY_DELAYS", (0.01,))
    monkeypatch.setattr(promote.os, "replace", refuse_the_new_folder)

    with pytest.raises(PermissionError):
        promote.promote_directory(staging, final)
    assert (final / "old.txt").read_text() == "previous"
    assert sorted(p.name for p in tmp_path.iterdir()) == [".tmp", "analysis"]


def test_promoting_a_folder_replaces_the_previous_results(tmp_path):
    final, staging = tmp_path / "analysis", tmp_path / ".tmp"
    final.mkdir()
    (final / "old.txt").write_text("previous")
    staging.mkdir()
    (staging / "new.txt").write_text("fresh")

    promote.promote_directory(staging, final)
    assert (final / "new.txt").read_text() == "fresh" and not (final / "old.txt").exists()
    assert sorted(p.name for p in tmp_path.iterdir()) == ["analysis"]


def test_unexpected_errors_are_retried_then_fail(client, sessions, data_dir, clip, monkeypatch):
    headers = sign_up(client)
    job_id = queue(client, headers, clip)

    def disk_full(*_args):
        raise OSError(28, "No space left on device", "/secret/path")

    monkeypatch.setattr(pipeline.scenes, "detect_scenes", disk_full)
    for attempt, status in [(1, "queued"), (2, "queued"), (3, "failed")]:
        run_one(sessions)
        job = client.get(f"/api/v1/jobs/{job_id}", headers=headers).json()
        assert (job["attempts"], job["status"]) == (attempt, status)
        assert job["error_message"] == "Processing error: No space left on device."
        assert result_files(data_dir) == []
    assert len(originals(data_dir)) == 1


def test_stopping_the_worker_queues_the_job_without_using_an_attempt(
    client, sessions, data_dir, clip, monkeypatch
):
    headers = sign_up(client)
    job_id = queue(client, headers, clip)
    stop = threading.Event()

    def interrupted(*args):
        stop.set()
        raise Cancelled

    real = pipeline.scenes.detect_scenes
    monkeypatch.setattr(pipeline.scenes, "detect_scenes", interrupted)
    run_one(sessions, stop=stop)
    job = client.get(f"/api/v1/jobs/{job_id}", headers=headers).json()
    assert (job["status"], job["attempts"], job["stage"]) == ("queued", 0, None)
    assert result_files(data_dir) == []

    monkeypatch.setattr(pipeline.scenes, "detect_scenes", real)
    run_one(sessions)
    assert client.get(f"/api/v1/jobs/{job_id}", headers=headers).json()["status"] == "completed"


def test_a_worker_that_lost_its_job_saves_nothing(client, sessions, data_dir, clip, monkeypatch):
    headers = sign_up(client)
    job_id = queue(client, headers, clip)
    real = pipeline.scenes.detect_scenes

    def taken_over(*args):
        with sessions() as db:
            db.execute(update(Job).values(worker_id="someone-else"))
            db.commit()
        return real(*args)

    monkeypatch.setattr(pipeline.scenes, "detect_scenes", taken_over)
    run_one(sessions)
    with sessions() as db:
        job = db.get(Job, job_id)
        assert (job.status, job.worker_id) == ("processing", "someone-else")
        assert db.scalar(select(VideoMedia)) is None
    assert result_files(data_dir) == []


def test_job_abandoned_by_a_crashed_worker_is_recovered(client, sessions, data_dir, clip):
    headers = sign_up(client)
    job_id = queue(client, headers, clip)
    with sessions() as db:
        job = job_service.claim_next_job(db, get_settings(), "crashed")
        video_id = job.video_id
        db.execute(update(Job).values(heartbeat_at=utc_now() - timedelta(hours=1)))
        db.commit()
    leftover = data_dir / "processed" / video_id / ".tmp-crashed" / "frames" / "000000.jpg"
    leftover.parent.mkdir(parents=True)
    leftover.write_bytes(b"partial")

    assert run_one(sessions, worker_id="replacement") == job_id
    assert not leftover.exists()
    job = client.get(f"/api/v1/jobs/{job_id}", headers=headers).json()
    assert (job["status"], job["attempts"]) == ("completed", 2)


def test_history_says_whether_a_worker_is_running(client):
    headers = sign_up(client)
    assert client.get("/api/v1/jobs", headers=headers).json()["worker_running"] is False
    worker_status.beat(get_settings())
    assert client.get("/api/v1/jobs", headers=headers).json()["worker_running"] is True


def test_missing_media_tools_fail_before_any_job_is_claimed(client, sessions, clip, monkeypatch, tmp_path):
    queue(client, sign_up(client), clip)
    monkeypatch.setattr(get_settings(), "ffmpeg_path", str(tmp_path))
    with pytest.raises(RuntimeError, match="FFmpeg was not found"):
        worker.check_setup(sessions, get_settings())
    with sessions() as db:
        assert db.scalar(select(Job.status)) == "queued"


# ---------- the real processes: API server, automatic worker, forced kill ----------

def free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def wait_for(check, seconds=60):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        value = check()
        if value:
            return value
        time.sleep(0.2)
    raise AssertionError("timed out")


def test_uploads_are_processed_automatically_and_survive_a_killed_server(tmp_path, clip):
    """Starts the real server twice. No worker is run by hand."""
    env = {
        **os.environ,
        "DATABASE_URL": f"sqlite:///{tmp_path / 'live.sqlite'}",
        "DATA_DIR": str(tmp_path / "data"),
        "WORKER_AUTOSTART": "true",
        "WORKER_POLL_INTERVAL_SECONDS": "0.2",
        "JOB_STALE_AFTER_SECONDS": "3",
        "MAX_VIDEO_SIZE_MB": "5",
        "MAX_VIDEO_DURATION_SECONDS": "900",
        "FRAME_SAMPLE_INTERVAL_SECONDS": "1",
    }
    env.pop("FFMPEG_PATH", None)
    subprocess.run([sys.executable, "-m", "alembic", "upgrade", "head"], cwd=BACKEND_DIR,
                   env=env, check=True, capture_output=True, timeout=120)
    port = free_port()
    base = f"http://127.0.0.1:{port}/api/v1"
    log = (tmp_path / "server.log").open("ab")

    def start():
        server = subprocess.Popen(
            [sys.executable, "-m", "uvicorn", "app.main:app", "--port", str(port)],
            cwd=BACKEND_DIR, env=env, stdout=log, stderr=log,
        )

        def up():
            try:
                return httpx.get(f"{base}/health").status_code == 200
            except httpx.HTTPError:
                return False

        wait_for(up)
        return server

    server = start()
    try:
        account = {"name": "A", "email": "live@example.com", "password": "Correct-horse-9"}
        httpx.post(f"{base}/auth/register", json=account)
        token = httpx.post(f"{base}/auth/login", json=account).json()["access_token"]
        headers = {"Authorization": f"Bearer {token}"}
        video_headers = {**headers, "Content-Type": "video/mp4", "X-Filename": "live.mp4"}

        def send():
            response = httpx.post(f"{base}/videos", content=clip, headers=video_headers)
            assert response.status_code == 201, response.text
            return response.json()["id"]

        def job(job_id):
            return httpx.get(f"{base}/jobs/{job_id}", headers=headers).json()

        def done(job_id):
            return wait_for(lambda: job(job_id)["status"] in ("completed", "failed") and job(job_id))

        assert done(send())["status"] == "completed"

        # Kill the server hard while there is work waiting; its worker must not be needed
        # to say goodbye. The next server finishes everything.
        waiting = [send() for _ in range(3)]
        server.kill()
        server.wait(timeout=30)
        server = start()
        assert [done(job_id)["status"] for job_id in waiting] == ["completed"] * 3
        listing = httpx.get(f"{base}/jobs", headers=headers).json()
        assert listing["total"] == 4 and listing["worker_running"] is True
        assert len(list((tmp_path / "data" / "uploads").rglob("*.mp4"))) == 4
    finally:
        server.kill()
        server.wait(timeout=30)
        log.close()
