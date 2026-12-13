"""Job queries and state changes. No HTTP code here.

Every state change is one conditional UPDATE, so two processes can never both
win the same transition. The worker (app/worker.py) uses the worker functions.
"""

from collections.abc import Sequence
from datetime import timedelta

from sqlalchemy import func, select, update
from sqlalchemy.orm import Session

from app.core.config import Settings
from app.db.base import Base
from app.models import Job
from app.models.job import JobStatus
from app.models.user import utc_now

_MAX_ERROR_LENGTH = 500


# ---------- reads and user actions (always scoped to the owner) ----------

def list_jobs(db: Session, user_id: int, limit: int, offset: int) -> tuple[list[Job], int]:
    owned = Job.user_id == user_id
    total = db.scalar(select(func.count()).select_from(Job).where(owned))
    jobs = db.scalars(
        select(Job).where(owned).order_by(Job.created_at.desc(), Job.id).limit(limit).offset(offset)
    ).all()
    return list(jobs), total


def get_job(db: Session, user_id: int, job_id: str) -> Job | None:
    return db.scalar(select(Job).where(Job.id == job_id, Job.user_id == user_id))


def requeue_failed_job(db: Session, user_id: int, job_id: str) -> bool:
    """User-requested retry. Only a failed job of this user can be requeued, once per failure."""
    return _update(
        db,
        [Job.id == job_id, Job.user_id == user_id, Job.status == JobStatus.FAILED],
        status=JobStatus.QUEUED,
        attempts=0,
        stage=None,
        error_message=None,
        worker_id=None,
        heartbeat_at=None,
        started_at=None,
        finished_at=None,
    )


# ---------- worker side ----------

def recover_stale_jobs(db: Session, settings: Settings) -> None:
    """Jobs whose worker stopped reporting are requeued, or failed after the last attempt."""
    cutoff = utc_now() - timedelta(seconds=settings.job_stale_after_seconds)
    stale = [Job.status == JobStatus.PROCESSING, Job.heartbeat_at < cutoff]
    _update(
        db,
        [*stale, Job.attempts >= settings.job_max_attempts],
        status=JobStatus.FAILED,
        error_message="Processing stopped responding and no attempts are left.",
        worker_id=None,
        finished_at=utc_now(),
    )
    _update(db, stale, status=JobStatus.QUEUED, worker_id=None, heartbeat_at=None)


def claim_next_job(db: Session, settings: Settings, worker_id: str) -> Job | None:
    """Atomically take the oldest queued job. `worker_id` must be unique per process."""
    recover_stale_jobs(db, settings)
    oldest = (
        select(Job.id)
        .where(Job.status == JobStatus.QUEUED)
        .order_by(Job.created_at, Job.id)
        .limit(1)
        .with_for_update(skip_locked=True)  # PostgreSQL; SQLite serialises writers itself
        .scalar_subquery()
    )
    now = utc_now()
    job_id = db.execute(
        update(Job)
        .where(Job.id == oldest, Job.status == JobStatus.QUEUED)
        .values(
            status=JobStatus.PROCESSING,
            worker_id=worker_id,
            heartbeat_at=now,
            started_at=now,
            finished_at=None,
            stage=None,
            error_message=None,  # left over from an earlier attempt
            attempts=Job.attempts + 1,
        )
        .returning(Job.id)
        .execution_options(synchronize_session=False)
    ).scalar_one_or_none()
    db.commit()
    return None if job_id is None else db.get(Job, job_id, populate_existing=True)


def heartbeat(db: Session, job_id: str, worker_id: str) -> bool:
    """False means this worker no longer owns the job and must stop working on it."""
    return _update(db, _held_by(job_id, worker_id), heartbeat_at=utc_now())


def set_stage(db: Session, job_id: str, worker_id: str, stage: str) -> bool:
    return _update(db, _held_by(job_id, worker_id), stage=stage, heartbeat_at=utc_now())


def complete_job(
    db: Session, job_id: str, worker_id: str, result: Base | None = None,
    extra: Sequence[Base] = (),
) -> bool:
    """Mark the job completed and save its result (and any `extra` rows) in one transaction.

    Nothing is saved if this worker no longer owns the job."""
    updated = db.execute(
        update(Job)
        .where(*_held_by(job_id, worker_id))
        .values(status=JobStatus.COMPLETED, stage=None, finished_at=utc_now())
        .execution_options(synchronize_session=False)
    )
    if updated.rowcount == 0:
        db.rollback()
        return False
    if result is not None:
        db.merge(result)
    for row in extra:
        db.merge(row)
    db.commit()
    db.expire_all()
    return True


def release_job(db: Session, job_id: str, worker_id: str) -> bool:
    """The worker is shutting down: queue the job again without using up an attempt."""
    return _update(
        db,
        _held_by(job_id, worker_id),
        status=JobStatus.QUEUED,
        attempts=Job.attempts - 1,
        stage=None,
        worker_id=None,
        heartbeat_at=None,
        started_at=None,
    )


def retry_or_fail(
    db: Session, settings: Settings, job_id: str, worker_id: str, stage: str, message: str
) -> bool:
    """For errors that may not happen again: queue again until attempts run out."""
    requeued = _update(
        db,
        [*_held_by(job_id, worker_id), Job.attempts < settings.job_max_attempts],
        status=JobStatus.QUEUED,
        stage=stage,
        error_message=message[:_MAX_ERROR_LENGTH],
        worker_id=None,
        heartbeat_at=None,
    )
    return requeued or fail_job(db, job_id, worker_id, stage, message)


def fail_job(db: Session, job_id: str, worker_id: str, stage: str, message: str) -> bool:
    """`message` is shown to the job's owner: callers must not include server paths."""
    return _update(
        db,
        _held_by(job_id, worker_id),
        status=JobStatus.FAILED,
        stage=stage,
        error_message=message[:_MAX_ERROR_LENGTH],
        finished_at=utc_now(),
    )


def _held_by(job_id: str, worker_id: str) -> list:
    return [Job.id == job_id, Job.worker_id == worker_id, Job.status == JobStatus.PROCESSING]


def _update(db: Session, conditions: list, **values) -> bool:
    result = db.execute(
        update(Job).where(*conditions).values(**values).execution_options(synchronize_session=False)
    )
    db.commit()
    db.expire_all()
    return result.rowcount > 0
