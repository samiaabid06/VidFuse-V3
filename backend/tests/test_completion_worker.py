"""A queued analysis must not wait forever when the AI libraries are missing."""

import threading

import pytest
from sqlalchemy import select

from app import worker
from app.core.config import get_settings
from app.db.session import create_session_factory
from app.models import VideoAnalysis
from app.services import analysis_service
from test_uploads import sign_up, upload
from media_samples import varied_clip


@pytest.fixture
def sessions(client, test_engine):
    return create_session_factory(test_engine)


def test_queued_analysis_fails_with_a_reason_and_can_be_retried(client, sessions, tmp_path, monkeypatch):
    settings = get_settings()
    monkeypatch.setattr(settings, "max_video_size_mb", 5)
    headers = sign_up(client)
    clip = varied_clip(tmp_path / "c.mp4")
    job = upload(client, headers, body=clip.read_bytes()).json()
    tools = worker.check_setup(sessions, settings)
    worker.run_next_job(sessions, settings, tools, "w1", threading.Event())
    assert client.get(f"/api/v1/jobs/{job['id']}/analysis", headers=headers).json()["status"] == "queued"

    with sessions() as db:
        assert analysis_service.fail_queued_unavailable(db, "AI libraries missing (torch).") == 1
        assert analysis_service.fail_queued_unavailable(db, "again") == 0  # nothing left queued
    body = client.get(f"/api/v1/jobs/{job['id']}/analysis", headers=headers).json()
    assert body["status"] == "failed" and "torch" in body["error_message"]
    retry = client.post(f"/api/v1/jobs/{job['id']}/analysis/retry", headers=headers)
    assert retry.status_code == 200
    with sessions() as db:
        assert db.scalar(select(VideoAnalysis.status)) == "queued"
