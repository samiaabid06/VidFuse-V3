"""State changes of the AI analysis of a video. No HTTP code here.

Same rules as job_service.py: every change is one conditional UPDATE, so two workers can
never win the same transition, and a worker that lost its claim cannot save anything.
"""

from datetime import timedelta

from sqlalchemy import select, update
from sqlalchemy.orm import Session

from app.core.config import Settings
from app.models import Video, VideoAnalysis
from app.models.user import utc_now
from app.models.video_analysis import AnalysisStatus as S

_MAX_ERROR_LENGTH = 500


# ---------- reads and user actions (always scoped to the owner) ----------

def get_owned(db: Session, user_id: int, video_id: str) -> VideoAnalysis | None:
    return db.scalar(
        select(VideoAnalysis)
        .join(Video, Video.id == VideoAnalysis.video_id)
        .where(VideoAnalysis.video_id == video_id, Video.user_id == user_id)
    )


def requeue_failed(db: Session, user_id: int, video_id: str) -> bool:
    """User-requested retry of a failed analysis of their own video."""
    owned = select(Video.id).where(Video.id == video_id, Video.user_id == user_id)
    return _update(
        db,
        [VideoAnalysis.video_id.in_(owned), VideoAnalysis.status == S.FAILED],
        status=S.QUEUED, attempts=0, stage=None, error_message=None, worker_id=None,
        heartbeat_at=None, started_at=None, finished_at=None, scoring_method=None,
        transcript_status=None, transcript_language=None, summary_text=None, summary_note=None,
        moments=None, highlight_duration_seconds=None, warnings=None, artifacts_key=None,
        extractor=None,
    )


# ---------- worker side ----------

def fail_queued_unavailable(db: Session, message: str) -> int:
    """No worker can run analyses (AI libraries missing): mark queued analyses failed with a
    clear reason, so they do not stay 'queued' forever. The owner can use Retry later."""
    result = db.execute(
        update(VideoAnalysis).where(VideoAnalysis.status == S.QUEUED).values(
            status=S.FAILED, stage="unavailable", error_message=message[:_MAX_ERROR_LENGTH],
            finished_at=utc_now())
        .execution_options(synchronize_session=False))
    db.commit()
    db.expire_all()
    return result.rowcount


def recover_stale(db: Session, settings: Settings) -> None:
    cutoff = utc_now() - timedelta(seconds=settings.job_stale_after_seconds)
    stale = [VideoAnalysis.status == S.PROCESSING, VideoAnalysis.heartbeat_at < cutoff]
    _update(
        db, [*stale, VideoAnalysis.attempts >= settings.job_max_attempts],
        status=S.FAILED, error_message="Analysis stopped responding and no attempts are left.",
        worker_id=None, finished_at=utc_now(),
    )
    _update(db, stale, status=S.QUEUED, worker_id=None, heartbeat_at=None)


def claim_next(db: Session, settings: Settings, worker_id: str) -> VideoAnalysis | None:
    """Atomically take the oldest queued analysis."""
    recover_stale(db, settings)
    oldest = (
        select(VideoAnalysis.video_id)
        .where(VideoAnalysis.status == S.QUEUED)
        .order_by(VideoAnalysis.created_at, VideoAnalysis.video_id)
        .limit(1)
        .with_for_update(skip_locked=True)
        .scalar_subquery()
    )
    now = utc_now()
    video_id = db.execute(
        update(VideoAnalysis)
        .where(VideoAnalysis.video_id == oldest, VideoAnalysis.status == S.QUEUED)
        .values(
            status=S.PROCESSING, worker_id=worker_id, heartbeat_at=now, started_at=now,
            finished_at=None, stage=None, error_message=None,
            attempts=VideoAnalysis.attempts + 1,
        )
        .returning(VideoAnalysis.video_id)
        .execution_options(synchronize_session=False)
    ).scalar_one_or_none()
    db.commit()
    return None if video_id is None else db.get(VideoAnalysis, video_id, populate_existing=True)


def heartbeat(db: Session, video_id: str, worker_id: str) -> bool:
    return _update(db, _held_by(video_id, worker_id), heartbeat_at=utc_now())


def set_stage(db: Session, video_id: str, worker_id: str, stage: str) -> bool:
    return _update(db, _held_by(video_id, worker_id), stage=stage, heartbeat_at=utc_now())


def complete(db: Session, video_id: str, worker_id: str, **results) -> bool:
    """Save the results and mark completed in one UPDATE. False if the claim was lost
    (for example because the video was deleted meanwhile): nothing is saved then."""
    return _update(
        db, _held_by(video_id, worker_id),
        status=S.COMPLETED, stage=None, error_message=None, finished_at=utc_now(), **results,
    )


def release(db: Session, video_id: str, worker_id: str) -> bool:
    """The worker is shutting down: queue again without using up an attempt."""
    return _update(
        db, _held_by(video_id, worker_id), status=S.QUEUED,
        attempts=VideoAnalysis.attempts - 1, stage=None, worker_id=None, heartbeat_at=None,
        started_at=None,
    )


def retry_or_fail(
    db: Session, settings: Settings, video_id: str, worker_id: str, stage: str, message: str
) -> bool:
    requeued = _update(
        db, [*_held_by(video_id, worker_id), VideoAnalysis.attempts < settings.job_max_attempts],
        status=S.QUEUED, stage=stage, error_message=message[:_MAX_ERROR_LENGTH],
        worker_id=None, heartbeat_at=None,
    )
    return requeued or fail(db, video_id, worker_id, stage, message)


def fail(db: Session, video_id: str, worker_id: str, stage: str, message: str) -> bool:
    """`message` is shown to the video's owner: callers must not include server paths."""
    return _update(
        db, _held_by(video_id, worker_id), status=S.FAILED, stage=stage,
        error_message=message[:_MAX_ERROR_LENGTH], finished_at=utc_now(),
    )


def _held_by(video_id: str, worker_id: str) -> list:
    return [
        VideoAnalysis.video_id == video_id, VideoAnalysis.worker_id == worker_id,
        VideoAnalysis.status == S.PROCESSING,
    ]


def _update(db: Session, conditions: list, **values) -> bool:
    result = db.execute(
        update(VideoAnalysis).where(*conditions).values(**values)
        .execution_options(synchronize_session=False)
    )
    db.commit()
    db.expire_all()
    return result.rowcount > 0
