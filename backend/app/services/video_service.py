"""Storing an upload: stream to disk, validate, then record the video and its job."""

import logging
import shutil
import tempfile
import threading
from collections.abc import AsyncIterator
from pathlib import Path

from fastapi.concurrency import run_in_threadpool
from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from app.core.config import Settings
from app.media import ffmpeg
from app.media.errors import MediaError
from app.media.promote import remove_file, replace_path
from app.models import Job, Video, VideoAnalysis, VideoMedia
from app.models.video import new_id
from app.services import video_validation as validation
from app.services import remote_storage
from app.services.file_access import safe_data_path

logger = logging.getLogger(__name__)

_WRITE_BUFFER = 1024 * 1024
_MEASURE_TIMEOUT_SECONDS = 60


class UploadTooLargeError(Exception):
    pass


def _read_duration(settings: Settings, path: Path, ext: str) -> float:
    """The length from the header or, for a valid file that does not state it there (screen and
    browser recordings, streaming downloads), measured with ffprobe."""
    try:
        return validation.read_duration(path, ext)
    except validation.UnknownDurationError:
        try:
            with tempfile.TemporaryDirectory(
                    prefix="vidfuse-probe-", ignore_cleanup_errors=True) as folder:
                duration = ffmpeg.measure_duration(
                    ffmpeg.find_tools(settings.ffmpeg_path), path, Path(folder),
                    _MEASURE_TIMEOUT_SECONDS, lambda: False)
        except (MediaError, RuntimeError, OSError) as error:
            logger.warning("Could not measure the length of an upload: %s", error)
            duration = None
        if not duration:
            raise
        return duration


async def store_upload(
    db: Session,
    settings: Settings,
    user_id: int,
    filename: str,
    content_type: str,
    chunks: AsyncIterator[bytes],
) -> Job:
    """Save the request body as a video owned by `user_id` and queue a job for it.

    On any failure (rejected file, client disconnect, database error) nothing is left behind.
    """
    name = validation.clean_filename(filename)
    ext = validation.check_declared_type(name, content_type)

    video_id = new_id()
    # Built only from our own values, so user input cannot influence the path.
    storage_key = f"uploads/{user_id}/{video_id}{ext}"
    final_path = settings.data_path / storage_key
    partial_path = final_path.with_name(final_path.name + ".part")
    final_path.parent.mkdir(parents=True, exist_ok=True)

    stored = False
    try:
        size = 0
        buffer = bytearray()
        with partial_path.open("xb") as file:
            async for chunk in chunks:
                size += len(chunk)
                if size > settings.max_video_size_bytes:
                    raise UploadTooLargeError
                buffer += chunk
                if len(buffer) >= _WRITE_BUFFER:
                    await run_in_threadpool(file.write, bytes(buffer))
                    buffer.clear()
            await run_in_threadpool(file.write, bytes(buffer))
        if size == 0:
            raise validation.InvalidVideoError("The file is empty.")

        duration = await run_in_threadpool(_read_duration, settings, partial_path, ext)
        if duration > settings.max_video_duration_seconds:
            raise validation.InvalidVideoError(
                f"The video is too long. The limit is {settings.max_video_duration_seconds} seconds."
            )
        # ffprobe has just read this file; on Windows its handle can outlive the
        # process by a moment, which would otherwise fail the upload.
        replace_path(partial_path, final_path)

        video = Video(
            id=video_id,
            user_id=user_id,
            original_filename=name,
            content_type=validation.ALLOWED_TYPES[ext][0],
            size_bytes=size,
            duration_seconds=duration,
            storage_key=storage_key,
        )
        job = Job(video=video, user_id=user_id)
        await run_in_threadpool(_save, db, job)
        stored = True
        return job
    finally:
        if not stored:
            for path in (partial_path, final_path):
                try:
                    path.unlink(missing_ok=True)
                except OSError:
                    logger.warning("Could not remove a rejected upload: %s", path.name)


def _save(db: Session, job: Job) -> None:
    """Video and job are committed together: there is never one without the other."""
    db.add(job)
    try:
        db.commit()
    except Exception:
        db.rollback()
        raise


def get_owned_video(db: Session, user_id: int, video_id: str) -> Video | None:
    return db.scalar(select(Video).where(Video.id == video_id, Video.user_id == user_id))


# ---------- deletion ----------

_PENDING_FILE = "pending-deletions.txt"


def delete_video(db: Session, settings: Settings, user_id: int, video_id: str) -> bool:
    """Delete a video of this user: database rows first (one transaction), then the files.

    A worker that is still processing the video loses its claim when the rows go, so it
    saves nothing and removes its own output. Returns False if the video is not this user's."""
    video = get_owned_video(db, user_id, video_id)
    if video is None:
        return False
    storage_key = video.storage_key
    try:
        for table in (VideoAnalysis, VideoMedia, Job):
            db.execute(delete(table).where(table.video_id == video_id))
        db.execute(delete(Video).where(Video.id == video_id))
        db.commit()
    except Exception:
        db.rollback()
        raise
    remove_files(settings, [storage_key, f"processed/{video_id}"])
    if remote_storage.enabled(settings):  # a network call: keep it out of the response time
        threading.Thread(target=remote_storage.delete, daemon=True,
                         args=(settings, [storage_key, f"processed/{video_id}"])).start()
    return True


def remove_files(settings: Settings, keys: list[str]) -> None:
    """Remove files or folders under DATA_DIR. Any that cannot be removed right now (for
    example a file another program still has open on Windows) are written to a list that
    the worker retries (purge_pending_deletions)."""
    leftovers = []
    for key in keys:
        try:
            path = safe_data_path(settings, key)
            if path.is_dir():
                shutil.rmtree(path)
            else:
                path.unlink(missing_ok=True)
        except ValueError:
            logger.error("Refused to delete a path outside the data directory")
        except OSError:
            logger.warning("Could not remove %s yet; will retry", key)
            leftovers.append(key)
    if leftovers:
        list_file = settings.data_path / _PENDING_FILE
        with list_file.open("a", encoding="utf-8") as file:
            file.writelines(f"{key}\n" for key in leftovers)


def purge_pending_deletions(settings: Settings) -> int:
    """Retry files that could not be removed earlier. Returns how many are still pending.

    Never raises: this runs in the worker's main loop, where an unreadable or briefly locked
    list must not be able to stop the worker."""
    list_file = settings.data_path / _PENDING_FILE
    try:
        keys = list_file.read_text(encoding="utf-8").split()
    except OSError:
        return 0
    if not remove_file(list_file):
        # The list itself is still held. Leave it where it is and retry the whole purge on the
        # next pass, rather than deleting the same files twice or losing the list.
        logger.warning("The pending-deletion list is still in use; retrying on the next pass.")
        return len(set(keys))
    remove_files(settings, sorted(set(keys)))
    try:
        return len(list_file.read_text(encoding="utf-8").split())
    except OSError:
        return 0
