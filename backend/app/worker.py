"""The job worker: claims queued jobs one at a time and processes their videos.

The API starts it automatically. To run it yourself (WORKER_AUTOSTART=false),
from the backend folder:  python -m app.worker
"""

import logging
import multiprocessing
import os
import shutil
import signal
import socket
import threading
import uuid
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session, sessionmaker

from app.core.config import Settings, get_settings
from app.db.session import SessionLocal
from app.media.errors import Cancelled, MediaError
from app.media.promote import promote_directory
from app.ml import availability
from app.models import Job, Video, VideoAnalysis, VideoMedia
from app.services import (
    analysis_service, job_service, remote_storage, video_service, worker_status,
)
from app.services.worker_supervisor import SETUP_FAILED

logger = logging.getLogger("vidfuse.worker")


def new_worker_id() -> str:
    return f"{socket.gethostname()[:40]}-{os.getpid()}-{uuid.uuid4().hex[:8]}"


class _Heartbeat:
    """Keeps the claim alive while a job runs, and notices if it has been lost."""

    def __init__(self, sessions: sessionmaker, settings: Settings, job_id: str, worker_id: str,
                 beat=job_service.heartbeat):
        self.lost = threading.Event()
        self._done = threading.Event()
        self._beat = beat
        self._args = (sessions, job_id, worker_id)
        self._interval = min(settings.job_stale_after_seconds / 4, 15)
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self) -> None:
        sessions, job_id, worker_id = self._args
        while not self._done.wait(self._interval):
            try:
                with sessions() as db:
                    if not self._beat(db, job_id, worker_id):
                        self.lost.set()
                        return
            except SQLAlchemyError:
                logger.warning("Could not record a heartbeat; trying again.")

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *_):
        self._done.set()
        self._thread.join()


def process_job(
    sessions: sessionmaker[Session], settings: Settings, tools, job: Job, worker_id: str,
    stop: threading.Event,
) -> None:
    """Process one claimed job and record the outcome. Originals are never deleted."""
    from app.media.pipeline import process_video

    stage = "starting"
    root = settings.data_path / "processed" / job.video_id
    staging = root / f".tmp-{uuid.uuid4().hex[:12]}"

    def on_stage(name: str) -> None:
        nonlocal stage
        stage = name
        with sessions() as db:
            if not job_service.set_stage(db, job.id, worker_id, name):
                raise Cancelled

    with _Heartbeat(sessions, settings, job.id, worker_id) as heartbeat:
        def cancel() -> bool:
            return stop.is_set() or heartbeat.lost.is_set()

        try:
            video = settings.data_path / job.video.storage_key
            remote_storage.ensure_local(settings, job.video.storage_key)
            if not video.is_file():
                raise MediaError("The video file is gone. Upload it again.")
            remote_storage.push_if_missing(settings, job.video.storage_key)
            _remove_unrecorded_results(sessions, settings, job.video_id, root)
            metadata = process_video(tools, settings, video, staging, on_stage, cancel)
            final = root / f"run-{uuid.uuid4().hex[:12]}"
            promote_directory(staging, final)
            remote_storage.mark_complete(final)
            record = VideoMedia(
                video_id=job.video_id,
                artifacts_key=final.relative_to(settings.data_path).as_posix(),
                **metadata,
            )
            saved = False
            try:
                with sessions() as db:
                    # The AI analysis is queued in the same transaction, so a completed
                    # media job never lacks its analysis row.
                    extra = [VideoAnalysis(video_id=job.video_id)] if settings.analysis_enabled else []
                    saved = job_service.complete_job(db, job.id, worker_id, record, extra=extra)
            finally:
                if not saved:
                    shutil.rmtree(final, ignore_errors=True)
            if saved:
                logger.info("Job %s completed", job.id)
                remote_storage.push(settings, record.artifacts_key)
        except Cancelled:
            if stop.is_set():
                with sessions() as db:
                    job_service.release_job(db, job.id, worker_id)
                logger.info("Job %s queued again because the worker is stopping", job.id)
        except MediaError as error:
            logger.warning("Job %s failed at %s: %s", job.id, stage, error)
            with sessions() as db:
                job_service.fail_job(db, job.id, worker_id, stage, str(error))
        except Exception as error:
            logger.exception("Job %s hit an unexpected error at %s", job.id, stage)
            # OSError.strerror has no file path in it; other messages might.
            detail = getattr(error, "strerror", None) or type(error).__name__
            with sessions() as db:
                job_service.retry_or_fail(
                    db, settings, job.id, worker_id, stage, f"Processing error: {detail}."
                )
        finally:
            shutil.rmtree(staging, ignore_errors=True)


def process_analysis(
    sessions: sessionmaker[Session], settings: Settings, tools, row: VideoAnalysis,
    worker_id: str, stop: threading.Event, models=None,
) -> None:
    """Run the AI analysis of one claimed video and record the outcome."""
    from app.ml.analysis import run_analysis

    video_id = row.video_id
    stage = "starting"

    def on_stage(name: str) -> None:
        nonlocal stage
        stage = name
        with sessions() as db:
            if not analysis_service.set_stage(db, video_id, worker_id, name):
                raise Cancelled

    with _Heartbeat(sessions, settings, video_id, worker_id,
                    beat=analysis_service.heartbeat) as heartbeat:
        def cancel() -> bool:
            return stop.is_set() or heartbeat.lost.is_set()

        media_dir = staging = final = None
        try:
            with sessions() as db:
                video = db.get(Video, video_id)
                media = db.get(VideoMedia, video_id)
                if video is None or media is None:
                    raise Cancelled  # deleted meanwhile, or never processed
                source = settings.data_path / video.storage_key
                media_dir = settings.data_path / media.artifacts_key
                facts = {"duration_seconds": media.duration_seconds, "has_audio": media.has_audio}
                keys = (video.storage_key, media.artifacts_key)
            remote_storage.ensure_local(settings, keys[0])
            remote_storage.ensure_local(settings, keys[1], is_dir=True)
            if not source.is_file():
                raise MediaError("The video file is gone. Upload it again.")
            for leftover in (*media_dir.glob(".analysis-tmp-*"),
                             *media_dir.glob("analysis.old-*")):
                shutil.rmtree(leftover, ignore_errors=True)
            staging = media_dir / f".analysis-tmp-{uuid.uuid4().hex[:12]}"
            result = run_analysis(
                settings=settings, tools=tools, video=source, media_dir=media_dir, media=facts,
                out_dir=staging, on_stage=on_stage, cancel=cancel, models=models,
            )
            final = media_dir / "analysis"
            promote_directory(staging, final)
            remote_storage.mark_complete(final)
            saved = False
            try:
                with sessions() as db:
                    saved = analysis_service.complete(
                        db, video_id, worker_id,
                        artifacts_key=final.relative_to(settings.data_path).as_posix(), **result)
            finally:
                if not saved:
                    shutil.rmtree(final, ignore_errors=True)
            if saved:
                logger.info("Analysis of video %s completed", video_id)
                remote_storage.push(settings, final.relative_to(settings.data_path).as_posix())
        except Cancelled:
            if stop.is_set():
                with sessions() as db:
                    analysis_service.release(db, video_id, worker_id)
                logger.info("Analysis %s queued again because the worker is stopping", video_id)
        except MediaError as error:
            logger.warning("Analysis %s failed at %s: %s", video_id, stage, error)
            with sessions() as db:
                analysis_service.fail(db, video_id, worker_id, stage, str(error))
        except Exception as error:
            logger.exception("Analysis %s hit an unexpected error at %s", video_id, stage)
            detail = getattr(error, "strerror", None) or type(error).__name__
            with sessions() as db:
                analysis_service.retry_or_fail(
                    db, settings, video_id, worker_id, stage, f"Analysis error: {detail}.")
        finally:
            if staging is not None:
                shutil.rmtree(staging, ignore_errors=True)


def run_next_analysis(
    sessions: sessionmaker[Session], settings: Settings, tools, worker_id: str,
    stop: threading.Event, models=None,
) -> str | None:
    """Claim and run one queued analysis. Returns the video id, or None if none is queued."""
    with sessions() as db:
        row = analysis_service.claim_next(db, settings, worker_id)
    if row is None:
        return None
    logger.info("Analysis of video %s claimed (attempt %s)", row.video_id, row.attempts)
    process_analysis(sessions, settings, tools, row, worker_id, stop, models)
    return row.video_id


def _remove_unrecorded_results(sessions, settings: Settings, video_id: str, root: Path) -> None:
    """Delete partial output left by an interrupted run. Recorded results are kept."""
    if not root.is_dir():
        return
    with sessions() as db:
        keep = db.scalar(select(VideoMedia.artifacts_key).where(VideoMedia.video_id == video_id))
    for folder in root.iterdir():
        if folder.is_dir() and folder.relative_to(settings.data_path).as_posix() != keep:
            shutil.rmtree(folder, ignore_errors=True)


def run_next_job(
    sessions: sessionmaker[Session], settings: Settings, tools, worker_id: str,
    stop: threading.Event,
) -> str | None:
    """Claim and process one job. Returns its id, or None if nothing is queued."""
    with sessions() as db:
        job = job_service.claim_next_job(db, settings, worker_id)
        if job is None:
            return None
        _ = job.video  # loaded before the session closes
    logger.info("Job %s claimed (attempt %s)", job.id, job.attempts)
    process_job(sessions, settings, tools, job, worker_id, stop)
    return job.id


def check_setup(sessions: sessionmaker[Session], settings: Settings):
    """Fail before claiming anything if this computer cannot process videos."""
    try:
        from app.media import pipeline  # noqa: F401  (imports OpenCV and PySceneDetect)
    except ImportError as error:
        raise RuntimeError(
            f"A media library is missing ({error.name}). See 'Media processing' in README.md."
        ) from error
    from app.media.ffmpeg import find_tools

    tools = find_tools(settings.ffmpeg_path)
    try:
        with sessions() as db:
            db.execute(select(VideoMedia.video_id).limit(1))
    except SQLAlchemyError as error:
        raise RuntimeError("The database is not up to date. Run: alembic upgrade head") from error
    return tools


def run(external_stop=None) -> int:
    """Process jobs until asked to stop. `external_stop` is set by the API process."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s:     [worker] %(message)s")
    settings = get_settings()
    stop = threading.Event()
    for name in ("SIGINT", "SIGTERM", "SIGBREAK"):  # SIGBREAK exists on Windows only
        if hasattr(signal, name):
            signal.signal(getattr(signal, name), lambda *_: stop.set())

    try:
        tools = check_setup(SessionLocal, settings)
    except (RuntimeError, OSError) as error:
        logger.error("%s", error)
        return SETUP_FAILED

    def keep_alive() -> None:
        parent = multiprocessing.parent_process()
        while not stop.is_set():
            if (external_stop is not None and external_stop.is_set()) or (
                parent is not None and not parent.is_alive()
            ):
                stop.set()
                return
            try:
                worker_status.beat(settings)
            except OSError:
                logger.warning("Could not write the worker status file.")
            stop.wait(worker_status.BEAT_SECONDS / 4)

    worker_status.beat(settings)
    threading.Thread(target=keep_alive, daemon=True).start()
    worker_id = new_worker_id()
    logger.info("Ready (FFmpeg %s)", tools.version)
    analysis_ready = settings.analysis_enabled and availability.available()
    if settings.analysis_enabled and not analysis_ready:
        logger.warning("AI libraries missing (%s): analyses stay queued. See README.md.",
                       ", ".join(availability.missing_libraries()))
    while not stop.is_set():
        analysed = None
        try:
            job_id = run_next_job(SessionLocal, settings, tools, worker_id, stop)
            if job_id is None and analysis_ready:
                analysed = run_next_analysis(SessionLocal, settings, tools, worker_id, stop)
            if job_id is None and settings.analysis_enabled and not analysis_ready:
                with SessionLocal() as db:
                    analysis_service.fail_queued_unavailable(
                        db, "AI analysis is not available on this server (missing libraries: "
                        + ", ".join(availability.missing_libraries())
                        + "). Install requirements-ml.txt, restart the worker, then use "
                        "Retry analysis.")
            if job_id is None and analysed is None:
                video_service.purge_pending_deletions(settings)
        except SQLAlchemyError:
            logger.exception("Database error; trying again.")
            job_id = None
        # Pause when idle, and after work that was queued again, so retries are spaced out.
        if (job_id is None and analysed is None) or (job_id and _is_queued(job_id)) or (
            analysed and _analysis_queued(analysed)
        ):
            stop.wait(settings.worker_poll_interval_seconds)
    logger.info("Stopped")
    return 0


def _is_queued(job_id: str) -> bool:
    try:
        with SessionLocal() as db:
            return db.scalar(select(Job.status).where(Job.id == job_id)) == "queued"
    except SQLAlchemyError:
        return True


def _analysis_queued(video_id: str) -> bool:
    try:
        with SessionLocal() as db:
            return db.scalar(
                select(VideoAnalysis.status).where(VideoAnalysis.video_id == video_id)
            ) == "queued"
    except SQLAlchemyError:
        return True


if __name__ == "__main__":
    raise SystemExit(run())
