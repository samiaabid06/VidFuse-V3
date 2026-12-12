"""Storing an upload: stream to disk, validate, then record the video and its job."""

import logging
from collections.abc import AsyncIterator

from fastapi.concurrency import run_in_threadpool
from sqlalchemy.orm import Session

from app.core.config import Settings
from app.models import Job, Video
from app.models.video import new_id
from app.services import video_validation as validation

logger = logging.getLogger(__name__)

_WRITE_BUFFER = 1024 * 1024


class UploadTooLargeError(Exception):
    pass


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

        duration = await run_in_threadpool(validation.read_duration, partial_path, ext)
        if duration > settings.max_video_duration_seconds:
            raise validation.InvalidVideoError(
                f"The video is too long. The limit is {settings.max_video_duration_seconds} seconds."
            )
        partial_path.replace(final_path)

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
