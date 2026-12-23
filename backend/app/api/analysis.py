import json

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from app.api.deps import get_current_user
from app.core.config import get_settings
from app.db.session import get_db
from app.models import User
from app.ml import availability
from app.schemas.analysis import AnalysisResult, Capabilities, Transcript
from app.schemas.job import JobPublic
from app.services import analysis_service, job_service
from app.services import remote_storage
from app.services.file_access import safe_data_path

router = APIRouter(prefix="/jobs/{job_id}/analysis", tags=["analysis"])
capabilities_router = APIRouter(prefix="/analysis", tags=["analysis"])


@capabilities_router.get("/capabilities", response_model=Capabilities)
def capabilities(_user: User = Depends(get_current_user)):
    """Whether AI analysis can run on this server, and what is missing if not."""
    settings = get_settings()
    missing = availability.missing_libraries()
    return {
        "enabled": settings.analysis_enabled,
        "libraries_installed": not missing,
        "missing_libraries": missing,
        "trained_checkpoint": settings.checkpoint_file.is_file(),
    }


def _owned_analysis(db: Session, user: User, job_id: str):
    job = job_service.get_job(db, user.id, job_id)
    if job is None:  # same answer for "missing" and "someone else's"
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Job not found")
    row = analysis_service.get_owned(db, user.id, job.video_id)
    if row is None:
        raise HTTPException(status.HTTP_409_CONFLICT, "This video has not been analysed.")
    return job, row


@router.get("", response_model=AnalysisResult)
def get_analysis(
    job_id: str, user: User = Depends(get_current_user), db: Session = Depends(get_db)
):
    """Summary, important moments and scoring method of the AI analysis."""
    _job, row = _owned_analysis(db, user, job_id)
    done = row.status == "completed"
    has_highlight = False
    if done and row.artifacts_key:
        remote_storage.ensure_local(get_settings(), row.artifacts_key, is_dir=True)
        try:
            has_highlight = (safe_data_path(get_settings(), row.artifacts_key)
                             / "highlight.mp4").is_file()
        except ValueError:
            pass
    return {
        "status": row.status, "stage": row.stage, "error_message": row.error_message,
        "finished_at": row.finished_at, "scoring_method": row.scoring_method,
        "scoring_note": (row.extractor or {}).get("scoring_note"),
        "transcript_status": row.transcript_status,
        "transcript_language": row.transcript_language, "summary_text": row.summary_text,
        "summary_note": row.summary_note, "moments": row.moments or [],
        "has_highlight": has_highlight,
        "highlight_duration_seconds": row.highlight_duration_seconds,
        "warnings": row.warnings or [], "extractor": row.extractor if done else None,
    }


@router.get("/transcript", response_model=Transcript)
def get_transcript(
    job_id: str, user: User = Depends(get_current_user), db: Session = Depends(get_db)
):
    _job, row = _owned_analysis(db, user, job_id)
    if row.status != "completed" or not row.artifacts_key:
        raise HTTPException(status.HTTP_409_CONFLICT, "The analysis is not finished.")
    remote_storage.ensure_local(get_settings(), row.artifacts_key, is_dir=True)
    try:
        path = safe_data_path(get_settings(), row.artifacts_key) / "transcript.json"
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        raise HTTPException(
            status.HTTP_409_CONFLICT, "The analysis results are no longer on disk."
        ) from None


@router.post("/retry", response_model=JobPublic)
def retry_analysis(
    job_id: str, user: User = Depends(get_current_user), db: Session = Depends(get_db)
):
    """Queue a failed analysis again."""
    job, _row = _owned_analysis(db, user, job_id)
    if not analysis_service.requeue_failed(db, user.id, job.video_id):
        raise HTTPException(status.HTTP_409_CONFLICT, "Only a failed analysis can be retried.")
    return job_service.get_job(db, user.id, job_id)
