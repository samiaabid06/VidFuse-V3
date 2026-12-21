import asyncio
from urllib.parse import quote

import pytest
from sqlalchemy import func, select
from starlette.requests import ClientDisconnect

from app.api import videos
from app.core.config import get_settings
from app.models import Job, User, Video
from app.services import video_service
from media_samples import run_ffmpeg
from video_samples import matroska, mp4, quicktime_without_ftyp

PASSWORD = "Correct-horse-9"


def sign_up(client, email="alice@example.com"):
    client.post("/api/v1/auth/register", json={"name": "A", "email": email, "password": PASSWORD})
    token = client.post("/api/v1/auth/login", json={"email": email, "password": PASSWORD}).json()
    return {"Authorization": f"Bearer {token['access_token']}"}


def upload(client, headers, name="talk.mp4", body=None, mime="video/mp4"):
    return client.post(
        "/api/v1/videos",
        content=mp4() if body is None else body,
        headers={**headers, "X-Filename": quote(name), "Content-Type": mime},
    )


def stored_files(data_dir):
    return [p for p in data_dir.rglob("*") if p.is_file()]


def counts(db):
    return tuple(db.scalar(select(func.count()).select_from(model)) for model in (Video, Job))


def test_authenticated_upload_stores_the_file_and_queues_a_job(client, db_session, data_dir):
    body = mp4(seconds=12.5)
    response = upload(client, sign_up(client), name="My talk.MP4", body=body)

    assert response.status_code == 201, response.text
    job = response.json()
    assert job["status"] == "queued" and job["attempts"] == 0 and job["error_message"] is None
    assert job["video"]["original_filename"] == "My talk.MP4"
    assert job["video"]["size_bytes"] == len(body)
    assert job["video"]["duration_seconds"] == 12.5
    assert job["created_at"].endswith(("Z", "+00:00"))

    video = db_session.scalar(select(Video))
    user = db_session.scalar(select(User))
    assert video.user_id == user.id == db_session.scalar(select(Job)).user_id
    assert video.storage_key == f"uploads/{user.id}/{video.id}.mp4"
    assert (data_dir / video.storage_key).read_bytes() == body
    assert stored_files(data_dir) == [data_dir / video.storage_key]
    assert video.storage_key not in response.text and str(data_dir) not in response.text


@pytest.mark.parametrize("headers", [{}, {"Authorization": "Bearer not-a-token"}])
def test_upload_without_a_valid_token_is_rejected(client, db_session, data_dir, headers):
    assert upload(client, headers).status_code == 401
    assert counts(db_session) == (0, 0) and not data_dir.exists()


@pytest.mark.parametrize(
    "name,mime,body",
    [
        ("talk.mp4", "video/mp4", mp4()),
        ("talk.mp4", "video/mp4", mp4(version=1)),
        ("talk.mov", "video/quicktime", mp4(brand=b"qt  ")),
        ("old.mov", "video/quicktime", quicktime_without_ftyp()),
        ("talk.webm", "video/webm", matroska()),
        ("talk.webm", "video/webm", matroska(unknown_size=True)),
        ("talk.mkv", "video/x-matroska", matroska(doctype="matroska")),
        ("talk.mkv", "video/matroska", matroska(doctype="matroska")),
    ],
)
def test_supported_formats(client, name, mime, body):
    response = upload(client, sign_up(client), name=name, mime=mime, body=body)
    assert response.status_code == 201, response.text
    assert response.json()["video"]["duration_seconds"] == 10


@pytest.mark.parametrize(
    "name,mime,body,message",
    [
        ("notes.txt", "text/plain", b"hello", "Unsupported file type"),
        ("talk.mp4.exe", "video/mp4", mp4(), "Unsupported file type"),
        ("talk", "video/mp4", mp4(), "Unsupported file type"),
        ("talk.mp4", "text/html", mp4(), "content type"),
        ("talk.mp4", "video/webm", mp4(), "content type"),
        ("talk.mp4", "video/mp4", b"<script>alert(1)</script>", "not a .mp4"),
        ("talk.mp4", "video/mp4", matroska(), "not a .mp4"),
        ("talk.webm", "video/webm", mp4(), "not a .webm"),
        ("talk.webm", "video/webm", matroska(doctype="matroska"), "not a .webm"),
        ("talk.mp4", "video/mp4", b"", "empty"),
        ("talk.mp4", "video/mp4", mp4()[:40], "damaged"),
        ("talk.mp4", "video/mp4", mp4()[:16], "length"),
        ("talk.mp4", "video/mp4", mp4(seconds=0), "length"),
        # A header box with no content, right at the end of the file.
        ("talk.mp4", "video/mp4", mp4()[:28] + b"\0\0\0\x10moov\0\0\0\x08mvhd", "damaged"),
        ("talk.webm", "video/webm", matroska(seconds=None), "length"),
    ],
)
def test_invalid_files_are_rejected_and_leave_nothing_behind(
    client, db_session, data_dir, name, mime, body, message
):
    response = upload(client, sign_up(client), name=name, mime=mime, body=body)
    assert response.status_code == 422
    assert message in response.json()["detail"]
    assert counts(db_session) == (0, 0) and stored_files(data_dir) == []


@pytest.mark.parametrize("seconds", [60, 120])
@pytest.mark.parametrize("name,mime,options", [
    ("plain.mp4", "video/mp4", []),
    # Written by browsers, screen recorders and streaming downloads: the header has no length,
    # or only that of the first fragment.
    ("recorded.mp4", "video/mp4", ["-movflags", "frag_keyframe+empty_moov"]),
    ("first-fragment.mp4", "video/mp4", ["-movflags", "frag_keyframe"]),
    ("recorded.webm", "video/webm", ["-live", "1"]),
    ("recorded.mkv", "video/x-matroska", ["-live", "1"]),
])
def test_real_one_and_two_minute_videos_are_accepted(
    client, tmp_path, name, mime, options, seconds
):
    path = tmp_path / name
    codec = ["-c:v", "libvpx", "-deadline", "realtime"] if name.endswith("webm") else ["-g", "50"]
    run_ffmpeg("-f", "lavfi", "-i", f"color=red:s=64x48:r=5:d={seconds}", *codec, *options, path)
    response = upload(client, sign_up(client), name=name, mime=mime, body=path.read_bytes())
    assert response.status_code == 201, response.text
    assert response.json()["video"]["duration_seconds"] == pytest.approx(seconds, abs=0.5)


def test_the_length_limit_also_applies_to_a_measured_length(
    client, db_session, data_dir, tmp_path, monkeypatch
):
    monkeypatch.setattr(get_settings(), "max_video_duration_seconds", 60)
    path = tmp_path / "recorded.mp4"
    run_ffmpeg("-f", "lavfi", "-i", "color=red:s=64x48:r=5:d=70", "-movflags",
               "frag_keyframe+empty_moov", path)
    response = upload(client, sign_up(client), body=path.read_bytes())
    assert response.status_code == 422 and "too long" in response.json()["detail"]
    assert counts(db_session) == (0, 0) and stored_files(data_dir) == []


def test_a_missing_ffprobe_gives_the_ordinary_message(client, monkeypatch):
    def missing(_path):
        raise RuntimeError("FFmpeg was not found.")

    monkeypatch.setattr(video_service.ffmpeg, "find_tools", missing)
    response = upload(client, sign_up(client), body=mp4(seconds=0))
    assert response.status_code == 422 and "length" in response.json()["detail"]


def test_a_refused_upload_is_received_to_the_end_before_answering(client):
    """Answering early resets the connection, which hides the reason from the browser."""
    response = upload(client, sign_up(client), mime="video/x-m4v", body=bytes(512 * 1024))
    assert response.status_code == 422 and "content type" in response.json()["detail"]

    received = []

    async def stream():
        for i in range(8):
            received.append(i)
            yield bytes(10)

    asyncio.run(videos._read_rest(stream(), 1000))
    assert len(received) == 8
    received.clear()
    asyncio.run(videos._read_rest(stream(), 25))
    assert len(received) == 3  # bounded


def test_video_longer_than_the_configured_limit_is_rejected(client, data_dir, monkeypatch):
    monkeypatch.setattr(get_settings(), "max_video_duration_seconds", 60)
    headers = sign_up(client)
    assert upload(client, headers, body=mp4(seconds=60)).status_code == 201
    response = upload(client, headers, body=mp4(seconds=61))
    assert response.status_code == 422 and "too long" in response.json()["detail"]
    assert len(stored_files(data_dir)) == 1


def test_size_limit_uses_the_declared_length(client, db_session, data_dir):
    response = upload(client, sign_up(client), body=mp4(padding=1024 * 1024))
    assert response.status_code == 413 and "1 MB" in response.json()["detail"]
    assert counts(db_session) == (0, 0) and stored_files(data_dir) == []


def test_size_limit_applies_while_streaming_without_a_declared_length(client, db_session, data_dir):
    def chunks():  # a generator is sent chunked, with no Content-Length
        yield mp4()
        for _ in range(3):
            yield bytes(512 * 1024)

    response = upload(client, sign_up(client), body=chunks())
    assert response.status_code == 413
    assert counts(db_session) == (0, 0) and stored_files(data_dir) == []


@pytest.mark.parametrize(
    "name,shown",
    [
        ("../../../etc/evil.mp4", "evil.mp4"),
        ("..\\..\\Windows\\evil.mp4", "evil.mp4"),
        ("C:\\Users\\me\\evil.mp4", "evil.mp4"),
        ("bad\x00\nname.mp4", "badname.mp4"),
        ("वीडियो ✓.mp4", "वीडियो ✓.mp4"),
        ("x" * 400 + ".mp4", "x" * 251 + ".mp4"),
    ],
)
def test_user_file_names_never_reach_the_file_system(client, data_dir, name, shown):
    response = upload(client, sign_up(client), name=name)
    assert response.status_code == 201, response.text
    assert response.json()["video"]["original_filename"] == shown
    [path] = stored_files(data_dir)
    assert path.parent.parent == data_dir / "uploads" and len(path.stem) == 32


def test_two_uploads_of_the_same_name_do_not_overwrite_each_other(client, data_dir):
    headers = sign_up(client)
    assert upload(client, headers).status_code == upload(client, headers).status_code == 201
    assert len(stored_files(data_dir)) == 2


@pytest.mark.parametrize("error", [ClientDisconnect(), RuntimeError("boom")])
def test_interrupted_upload_leaves_no_partial_file(client, db_session, data_dir, error):
    async def chunks():
        yield mp4()
        raise error

    with pytest.raises(type(error)):
        asyncio.run(
            video_service.store_upload(
                db_session, get_settings(), 1, "a.mp4", "video/mp4", chunks()
            )
        )
    assert stored_files(data_dir) == [] and counts(db_session) == (0, 0)


def test_database_failure_removes_the_stored_file(client, db_session, data_dir):
    async def chunks():
        yield mp4()

    # User 999 does not exist, so the foreign key makes the commit fail.
    with pytest.raises(Exception, match="FOREIGN KEY"):
        asyncio.run(
            video_service.store_upload(
                db_session, get_settings(), 999, "a.mp4", "video/mp4", chunks()
            )
        )
    assert stored_files(data_dir) == [] and counts(db_session) == (0, 0)


def test_disk_error_is_reported_without_paths(client, db_session, data_dir):
    data_dir.parent.mkdir(exist_ok=True)
    data_dir.write_text("a file where the folder should be")
    response = upload(client, sign_up(client))
    assert response.status_code == 500
    assert response.json() == {"detail": "The file could not be saved."}


def test_limits_come_from_configuration(client):
    assert client.get("/api/v1/videos/limits").status_code == 401
    assert client.get("/api/v1/videos/limits", headers=sign_up(client)).json() == {
        "max_size_bytes": 1024 * 1024,
        "max_duration_seconds": 900,
        "allowed_extensions": [".mp4", ".mov", ".webm", ".mkv"],
    }
