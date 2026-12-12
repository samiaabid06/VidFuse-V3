import threading
from datetime import timedelta

from sqlalchemy import select, update

from app.core.config import get_settings
from app.db.session import create_db_engine, create_session_factory
from app.models import Job, Video
from app.models.user import utc_now
from app.services import job_service
from test_uploads import sign_up, stored_files, upload


def new_job(client, headers, name="talk.mp4"):
    response = upload(client, headers, name=name)
    assert response.status_code == 201, response.text
    return response.json()["id"]


def claim(db, worker="w1"):
    return job_service.claim_next_job(db, get_settings(), worker)


def make_stale(db, job_id):
    db.execute(update(Job).where(Job.id == job_id).values(heartbeat_at=utc_now() - timedelta(hours=1)))
    db.commit()


# ---------- API: status, history, ownership ----------

def test_status_and_history_for_the_owner(client):
    headers = sign_up(client)
    first, second = new_job(client, headers, "one.mp4"), new_job(client, headers, "two.mp4")

    assert client.get(f"/api/v1/jobs/{first}", headers=headers).json()["status"] == "queued"
    history = client.get("/api/v1/jobs", headers=headers).json()
    assert history["total"] == 2
    assert [j["id"] for j in history["items"]] == [second, first]  # newest first

    page = client.get("/api/v1/jobs?limit=1&offset=1", headers=headers).json()
    assert page["total"] == 2 and [j["id"] for j in page["items"]] == [first]
    assert client.get("/api/v1/jobs?limit=1000", headers=headers).status_code == 422


def test_other_users_cannot_see_or_retry_a_job(client, db_session):
    alice, bob = sign_up(client), sign_up(client, "bob@example.com")
    job_id = new_job(client, alice)

    assert client.get("/api/v1/jobs", headers=bob).json() == {"items": [], "total": 0, "worker_running": False}
    assert client.get(f"/api/v1/jobs/{job_id}", headers=bob).status_code == 404
    db_session.execute(update(Job).values(status="failed"))
    db_session.commit()
    assert client.post(f"/api/v1/jobs/{job_id}/retry", headers=bob).status_code == 404
    assert db_session.scalar(select(Job.status)) == "failed"


def test_job_endpoints_require_authentication(client):
    assert client.get("/api/v1/jobs").status_code == 401
    assert client.get("/api/v1/jobs/abc").status_code == 401
    assert client.post("/api/v1/jobs/abc/retry").status_code == 401


def test_unknown_job_is_not_found(client):
    assert client.get("/api/v1/jobs/nope", headers=sign_up(client)).status_code == 404


def test_retry_only_works_once_and_only_for_failed_jobs(client, db_session, data_dir):
    headers = sign_up(client)
    job_id = new_job(client, headers)
    retry = f"/api/v1/jobs/{job_id}/retry"
    assert client.post(retry, headers=headers).status_code == 409  # still queued

    claim(db_session)
    job_service.fail_job(db_session, job_id, "w1", "frames", "Could not read the video")
    failed = client.get(f"/api/v1/jobs/{job_id}", headers=headers).json()
    assert (failed["status"], failed["stage"], failed["error_message"]) == (
        "failed", "frames", "Could not read the video",
    )
    assert "w1" not in str(failed)

    retried = client.post(retry, headers=headers).json()
    assert retried["status"] == "queued" and retried["attempts"] == 0
    assert retried["error_message"] is None and retried["finished_at"] is None
    assert client.post(retry, headers=headers).status_code == 409


def test_retry_is_refused_when_the_file_is_gone(client, db_session, data_dir):
    headers = sign_up(client)
    job_id = new_job(client, headers)
    db_session.execute(update(Job).values(status="failed"))
    db_session.commit()
    stored_files(data_dir)[0].unlink()
    response = client.post(f"/api/v1/jobs/{job_id}/retry", headers=headers)
    assert response.status_code == 409 and "gone" in response.json()["detail"]


# ---------- persistence and worker safety ----------

def test_jobs_survive_a_restart(client, test_engine):
    headers = sign_up(client)
    job_id = new_job(client, headers)

    engine = create_db_engine(test_engine.url)  # a new engine, as a restarted server would use
    with create_session_factory(engine)() as db:
        assert db.get(Job, job_id).status == "queued"
        assert db.get(Video, db.get(Job, job_id).video_id) is not None
    engine.dispose()


def test_claim_takes_the_oldest_queued_job_once(client, db_session):
    headers = sign_up(client)
    first, second = new_job(client, headers), new_job(client, headers)

    job = claim(db_session, "w1")
    assert (job.id, job.status, job.worker_id, job.attempts) == (first, "processing", "w1", 1)
    assert job.heartbeat_at is not None and job.started_at is not None
    assert claim(db_session, "w2").id == second
    assert claim(db_session, "w3") is None


def test_concurrent_workers_never_claim_the_same_job(client, test_engine):
    headers = sign_up(client)
    expected = {new_job(client, headers) for _ in range(12)}
    claimed, errors = [], []
    start = threading.Barrier(6)

    def work(number):
        engine = create_db_engine(test_engine.url)  # its own connections, like a separate process
        try:
            with create_session_factory(engine)() as db:
                start.wait()
                while job := claim(db, f"w{number}"):
                    claimed.append(job.id)
        except Exception as error:  # reported by the assertion below
            errors.append(error)
        finally:
            engine.dispose()

    threads = [threading.Thread(target=work, args=(n,)) for n in range(6)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=60)

    assert errors == []
    assert len(claimed) == len(set(claimed)) == 12 and set(claimed) == expected


def test_only_the_owning_worker_can_update_a_job(client, db_session):
    new_job(client, sign_up(client))
    job_id = claim(db_session).id
    assert not job_service.heartbeat(db_session, job_id, "other")
    assert not job_service.complete_job(db_session, job_id, "other")
    assert not job_service.fail_job(db_session, job_id, "other", "x", "y")
    assert job_service.heartbeat(db_session, job_id, "w1")
    assert job_service.complete_job(db_session, job_id, "w1")
    assert not job_service.fail_job(db_session, job_id, "w1", "x", "y")  # already finished
    assert db_session.get(Job, job_id).status == "completed"


def test_stale_job_is_requeued_then_failed_after_the_last_attempt(client, db_session):
    new_job(client, sign_up(client))
    job_id = claim(db_session, "w1").id
    assert claim(db_session, "w2") is None  # a live job is not taken over

    for attempt in (2, 3):
        make_stale(db_session, job_id)
        job = claim(db_session, f"w{attempt}")
        assert (job.id, job.attempts) == (job_id, attempt)
    assert not job_service.complete_job(db_session, job_id, "w1")  # the old worker lost it

    make_stale(db_session, job_id)
    assert claim(db_session, "w4") is None
    job = db_session.get(Job, job_id)
    assert job.status == "failed" and job.error_message and job.finished_at


def test_long_error_messages_are_truncated(client, db_session):
    new_job(client, sign_up(client))
    job_id = claim(db_session).id
    job_service.fail_job(db_session, job_id, "w1", "stage", "e" * 2000)
    assert len(db_session.get(Job, job_id).error_message) == 500
