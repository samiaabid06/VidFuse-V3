"""Playback with HTTP Range, link tokens, ownership, and deletion of a video's data."""

import json
import threading
from datetime import timedelta
from urllib.parse import quote

import pytest
from sqlalchemy import func, select, update

from app import worker
from app.core.config import get_settings
from app.core.security import create_access_token, create_asset_token
from app.db.session import create_session_factory
from app.models import Job, Video, VideoAnalysis, VideoMedia
from app.media import promote
from app.services import job_service, video_service
from app.services.file_access import safe_data_path
from media_samples import three_scenes
from test_uploads import sign_up, upload


@pytest.fixture(scope="module")
def clip(tmp_path_factory):
    return three_scenes(tmp_path_factory.mktemp("mgmt") / "clip.mp4", audio=False).read_bytes()


@pytest.fixture
def sessions(client, test_engine):
    return create_session_factory(test_engine)


def make(client, headers, body):
    job = upload(client, headers, body=body).json()
    return job["id"], job["video"]["id"]


def process(sessions):
    settings = get_settings()
    tools = worker.check_setup(sessions, settings)
    return worker.run_next_job(sessions, settings, tools, "w1", threading.Event())


# ---------- streaming and HTTP Range ----------

def test_owner_streams_the_original_and_seeking_works(client, clip):
    alice = sign_up(client)
    _job, vid = make(client, alice, clip)
    url = f"/api/v1/videos/{vid}/stream"

    full = client.get(url, headers=alice)
    assert full.status_code == 200 and full.content == clip
    assert full.headers["accept-ranges"] == "bytes" and full.headers["content-type"] == "video/mp4"

    part = client.get(url, headers={**alice, "Range": "bytes=100-299"})
    assert part.status_code == 206 and part.content == clip[100:300]
    assert part.headers["content-range"] == f"bytes 100-299/{len(clip)}"
    assert part.headers["content-length"] == "200"

    tail = client.get(url, headers={**alice, "Range": "bytes=-50"})
    assert tail.status_code == 206 and tail.content == clip[-50:]

    open_ended = client.get(url, headers={**alice, "Range": f"bytes={len(clip) - 10}-"})
    assert open_ended.content == clip[-10:] and open_ended.status_code == 206

    clamped = client.get(url, headers={**alice, "Range": f"bytes=0-{len(clip) * 10}"})
    assert clamped.status_code == 206 and clamped.content == clip


@pytest.mark.parametrize("value", [f"bytes=99999999-", "bytes=10-5", "bytes=-0"])
def test_unsatisfiable_ranges_get_416(client, clip, value):
    alice = sign_up(client)
    _job, vid = make(client, alice, clip)
    response = client.get(f"/api/v1/videos/{vid}/stream", headers={**alice, "Range": value})
    assert response.status_code == 416
    assert response.headers["content-range"] == f"bytes */{len(clip)}"


@pytest.mark.parametrize("value", ["bytes=0-1,5-6", "items=0-5", "garbage"])
def test_unsupported_range_forms_serve_the_whole_file(client, clip, value):
    alice = sign_up(client)
    _job, vid = make(client, alice, clip)
    response = client.get(f"/api/v1/videos/{vid}/stream", headers={**alice, "Range": value})
    assert response.status_code == 200 and response.content == clip


# ---------- who may fetch a video ----------

def test_other_users_and_anonymous_callers_cannot_stream(client, clip):
    alice, bob = sign_up(client), sign_up(client, "bob@example.com")
    _job, vid = make(client, alice, clip)
    url = f"/api/v1/videos/{vid}/stream"
    assert client.get(url, headers=bob).status_code == 404
    assert client.get(url).status_code == 401
    assert client.get(url, headers={"Authorization": "Bearer nonsense"}).status_code == 401
    assert client.get("/api/v1/videos/" + "0" * 32 + "/stream", headers=alice).status_code == 404
    for kind in ("original", "transcript", "summary", "highlight"):
        assert client.get(f"/api/v1/videos/{vid}/download/{kind}", headers=bob).status_code == 404
    assert client.delete(f"/api/v1/videos/{vid}", headers=bob).status_code == 404
    assert client.post(f"/api/v1/videos/{vid}/access-token", headers=bob).status_code == 404


def test_link_token_plays_only_its_own_video(client, clip):
    alice, bob = sign_up(client), sign_up(client, "bob@example.com")
    _job, mine = make(client, alice, clip)
    _job, other = make(client, alice, clip + b"x")
    issued = client.post(f"/api/v1/videos/{mine}/access-token", headers=alice).json()
    assert 0 < issued["expires_in"] <= 7200
    token = issued["token"]

    assert client.get(f"/api/v1/videos/{mine}/stream?token={token}").content == clip
    ranged = client.get(f"/api/v1/videos/{mine}/stream?token={token}", headers={"Range": "bytes=0-9"})
    assert ranged.status_code == 206
    assert client.get(f"/api/v1/videos/{other}/stream?token={token}").status_code == 401
    assert client.get(f"/api/v1/videos/{mine}/stream?token=garbage").status_code == 401

    # A token for Bob's id of the same video number is no use either: it names a user.
    bob_token = create_asset_token(2, mine, timedelta(minutes=5))
    assert client.get(f"/api/v1/videos/{mine}/stream?token={bob_token}").status_code == 404
    expired = create_asset_token(1, mine, timedelta(seconds=-5))
    assert client.get(f"/api/v1/videos/{mine}/stream?token={expired}").status_code == 401


def test_a_link_token_cannot_be_used_to_log_in_and_a_login_token_is_not_a_link(client, clip):
    alice = sign_up(client)
    _job, vid = make(client, alice, clip)
    link = client.post(f"/api/v1/videos/{vid}/access-token", headers=alice).json()["token"]
    assert client.get("/api/v1/auth/me", headers={"Authorization": f"Bearer {link}"}).status_code == 401
    assert client.get("/api/v1/jobs", headers={"Authorization": f"Bearer {link}"}).status_code == 401
    login = alice["Authorization"].split()[1]
    assert client.get(f"/api/v1/videos/{vid}/stream?token={login}").status_code == 401


def test_disabled_account_link_token_is_refused(client, clip, db_session):
    from app.models import User

    alice = sign_up(client)
    _job, vid = make(client, alice, clip)
    link = client.post(f"/api/v1/videos/{vid}/access-token", headers=alice).json()["token"]
    db_session.execute(update(User).values(is_active=False))
    db_session.commit()
    assert client.get(f"/api/v1/videos/{vid}/stream?token={link}").status_code == 403


# ---------- path safety ----------

@pytest.mark.parametrize("key", ["../outside.txt", "uploads/../../outside.txt", "/etc/passwd", "", "."])
def test_paths_outside_the_data_directory_are_refused(data_dir, key):
    with pytest.raises(ValueError):
        safe_data_path(get_settings(), key)


def test_a_damaged_storage_key_cannot_expose_other_files(client, clip, db_session, data_dir):
    alice = sign_up(client)
    _job, vid = make(client, alice, clip)
    (data_dir.parent / "secret.txt").write_text("private")
    db_session.execute(update(Video).values(storage_key="../secret.txt"))
    db_session.commit()
    response = client.get(f"/api/v1/videos/{vid}/stream", headers=alice)
    assert response.status_code == 404 and b"private" not in response.content


def test_symlink_pointing_outside_is_refused(data_dir, tmp_path):
    outside = tmp_path / "outside.txt"
    outside.write_text("x")
    (data_dir).mkdir(parents=True, exist_ok=True)
    try:
        (data_dir / "link.txt").symlink_to(outside)
    except OSError:
        pytest.skip("symlinks not permitted here")
    with pytest.raises(ValueError):
        safe_data_path(get_settings(), "link.txt")


# ---------- deletion ----------

def everything(db):
    return [db.scalar(select(func.count()).select_from(m)) for m in (Video, Job, VideoMedia, VideoAnalysis)]


def test_delete_removes_rows_original_frames_and_outputs(client, sessions, db_session, data_dir, clip):
    alice = sign_up(client)
    job_id, vid = make(client, alice, clip)
    process(sessions)
    analysis_dir = data_dir / "processed" / vid
    media = db_session.scalar(select(VideoMedia))
    (data_dir / media.artifacts_key / "analysis").mkdir()
    (data_dir / media.artifacts_key / "analysis" / "highlight.mp4").write_bytes(b"x")
    assert everything(db_session) == [1, 1, 1, 1] and analysis_dir.is_dir()

    response = client.delete(f"/api/v1/videos/{vid}", headers=alice)
    assert response.status_code == 204 and response.content == b""
    db_session.expire_all()
    assert everything(db_session) == [0, 0, 0, 0]
    assert [p for p in data_dir.rglob("*") if p.is_file()] == []
    assert not analysis_dir.exists()
    assert client.get(f"/api/v1/jobs/{job_id}", headers=alice).status_code == 404
    assert client.delete(f"/api/v1/videos/{vid}", headers=alice).status_code == 404


def test_delete_only_touches_the_requested_video(client, sessions, db_session, data_dir, clip):
    alice = sign_up(client)
    _j1, keep = make(client, alice, clip)
    _j2, drop = make(client, alice, clip + b"y")
    process(sessions)
    process(sessions)
    assert client.delete(f"/api/v1/videos/{drop}", headers=alice).status_code == 204
    db_session.expire_all()
    assert everything(db_session) == [1, 1, 1, 1]
    assert (data_dir / "processed" / keep).is_dir() and not (data_dir / "processed" / drop).exists()
    assert client.get(f"/api/v1/videos/{keep}/stream", headers=alice).content == clip


def test_deleting_while_a_worker_is_processing_leaves_no_files(client, sessions, db_session, data_dir, clip):
    alice = sign_up(client)
    _job, vid = make(client, alice, clip)
    settings = get_settings()
    with sessions() as db:
        claimed = job_service.claim_next_job(db, settings, "w1")
        _ = claimed.video
    assert client.delete(f"/api/v1/videos/{vid}", headers=alice).status_code == 204
    tools = worker.check_setup(sessions, settings)
    worker.process_job(sessions, settings, tools, claimed, "w1", threading.Event())
    db_session.expire_all()
    assert everything(db_session) == [0, 0, 0, 0]
    assert [p for p in data_dir.rglob("*") if p.is_file()] == []


def test_files_that_cannot_be_removed_are_retried_later(client, db_session, data_dir, clip, monkeypatch):
    alice = sign_up(client)
    _job, vid = make(client, alice, clip)
    key = db_session.scalar(select(Video.storage_key))
    real_unlink = type(data_dir).unlink

    def locked(self, *args, **kwargs):  # like a file still open on Windows
        if self.name.endswith(".mp4"):
            raise PermissionError(13, "in use")
        return real_unlink(self, *args, **kwargs)

    with monkeypatch.context() as locked_files:
        locked_files.setattr(type(data_dir), "unlink", locked)
        assert client.delete(f"/api/v1/videos/{vid}", headers=alice).status_code == 204
        db_session.expire_all()
        assert everything(db_session) == [0, 0, 0, 0]  # rows are gone regardless
        assert (data_dir / key).exists()
        assert key in (data_dir / "pending-deletions.txt").read_text().split()
        assert video_service.purge_pending_deletions(get_settings()) == 1  # still locked
    assert video_service.purge_pending_deletions(get_settings()) == 0
    assert not (data_dir / key).exists()


def test_a_locked_deletion_list_defers_instead_of_stopping_the_worker(
    client, db_session, data_dir, clip, monkeypatch
):
    """purge_pending_deletions runs in the worker's main loop, which only handles database
    errors. If the list file itself is briefly held, it must defer, not raise."""
    alice = sign_up(client)
    _job, vid = make(client, alice, clip)
    key = db_session.scalar(select(Video.storage_key))
    real_unlink = type(data_dir).unlink

    def locked(self, *args, **kwargs):
        if self.name in ("pending-deletions.txt",) or self.name.endswith(".mp4"):
            raise PermissionError(32, "in use")
        return real_unlink(self, *args, **kwargs)

    with monkeypatch.context() as held:
        held.setattr(type(data_dir), "unlink", locked)
        assert client.delete(f"/api/v1/videos/{vid}", headers=alice).status_code == 204
        list_file = data_dir / "pending-deletions.txt"
        assert key in list_file.read_text().split()

        held.setattr(promote, "RETRY_DELAYS", (0.01, 0.01))
        assert video_service.purge_pending_deletions(get_settings()) == 1  # deferred, not raised
        assert list_file.exists() and key in list_file.read_text().split()  # nothing was lost

    assert video_service.purge_pending_deletions(get_settings()) == 0
    assert not (data_dir / key).exists()


def test_deletion_never_follows_a_key_outside_the_data_directory(data_dir, tmp_path):
    victim = tmp_path / "victim.txt"
    victim.write_text("keep me")
    video_service.remove_files(get_settings(), ["../victim.txt"])
    assert victim.read_text() == "keep me"
