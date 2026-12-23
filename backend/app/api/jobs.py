import json

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy.orm import Session

from app.api.deps import get_current_user
from app.core.config import get_settings
from app.db.session import get_db
from app.models import Job, User, VideoMedia
from app.models.job import JobStatus
from app.schemas.job import JobList, JobPublic, MediaResult
from app.services import job_service, remote_storage, worker_status

router = APIRouter(prefix="/jobs", tags=["jobs"])


def _owned_job(db: Session, user: User, job_id: str) -> Job:
    job = job_service.get_job(db, user.id, job_id)
    if job is None:  # same answer for "missing" and "someone else's"
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Job not found")
    return job


@router.get("", response_model=JobList)
def list_jobs(
    limit: int = Query(20, ge=1, le=100),
    offset: int = Query(0, ge=0),
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """The current user's uploads and their jobs, newest first."""
    items, total = job_service.list_jobs(db, user.id, limit, offset)
    running = worker_status.is_running(get_settings())
    return {"items": items, "total": total, "worker_running": running}


@router.get("/{job_id}", response_model=JobPublic)
def get_job(job_id: str, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    return _owned_job(db, user, job_id)


@router.post("/{job_id}/retry", response_model=JobPublic)
def retry_job(job_id: str, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    job = _owned_job(db, user, job_id)
    remote_storage.ensure_local(get_settings(), job.video.storage_key)
    if not (get_settings().data_path / job.video.storage_key).is_file():
        raise HTTPException(status.HTTP_409_CONFLICT, "The video file is gone. Upload it again.")
    if not job_service.requeue_failed_job(db, user.id, job_id):
        raise HTTPException(status.HTTP_409_CONFLICT, "Only a failed job can be retried.")
    return _owned_job(db, user, job_id)


@router.get("/{job_id}/media", response_model=MediaResult)
def get_media(job_id: str, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    """Metadata, sampled frame times and scenes of a processed video."""
    job = _owned_job(db, user, job_id)
    media = db.get(VideoMedia, job.video_id)
    if job.status != JobStatus.COMPLETED or media is None:
        raise HTTPException(status.HTTP_409_CONFLICT, "This video has not been processed.")
    remote_storage.ensure_local(get_settings(), media.artifacts_key, is_dir=True)
    folder = get_settings().data_path / media.artifacts_key
    try:
        frames = json.loads((folder / "frames.json").read_text(encoding="utf-8"))
        scenes = json.loads((folder / "scenes.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        raise HTTPException(
            status.HTTP_409_CONFLICT, "The processing results are no longer on disk."
        ) from None
    fields = {c.name: getattr(media, c.name) for c in VideoMedia.__table__.columns}
    return {**fields, "frames": frames, "scenes": scenes}
