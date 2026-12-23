import logging
from datetime import timedelta
from typing import Literal
from urllib.parse import unquote

from fastapi import APIRouter, Depends, Header, HTTPException, Request, Response, status
from sqlalchemy.orm import Session
from starlette.requests import ClientDisconnect

from app.api.deps import get_current_user, get_video_asset_user
from app.core.config import get_settings
from app.core.security import create_asset_token
from app.db.session import get_db
from app.models import Job, User, VideoAnalysis
from app.schemas.analysis import AccessToken
from app.schemas.job import JobPublic, UploadLimits
from app.services import video_service
from app.services import remote_storage
from app.services.file_access import file_response, safe_data_path
from app.services.video_validation import ALLOWED_TYPES, InvalidVideoError

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/videos", tags=["videos"])

_BINARY = {"schema": {"type": "string", "format": "binary"}}


@router.get("/limits", response_model=UploadLimits)
def limits(_user: User = Depends(get_current_user)) -> UploadLimits:
    settings = get_settings()
    return UploadLimits(
        max_size_bytes=settings.max_video_size_bytes,
        max_duration_seconds=settings.max_video_duration_seconds,
        allowed_extensions=list(ALLOWED_TYPES),
    )


async def _read_rest(stream, limit: int) -> None:
    """Receive and discard what is left of a refused upload.

    Answering while the browser is still sending makes the connection reset, and the user then
    sees "could not reach the server" instead of the reason."""
    received = 0
    try:
        async for chunk in stream:
            received += len(chunk)
            if received > limit:
                return
    except ClientDisconnect:
        pass


@router.post(
    "",
    response_model=JobPublic,
    status_code=status.HTTP_201_CREATED,
    openapi_extra={
        "requestBody": {
            "required": True,
            "content": {mime: _BINARY for types in ALLOWED_TYPES.values() for mime in types},
        }
    },
)
async def upload_video(
    request: Request,
    x_filename: str = Header(description="Original file name, percent-encoded (UTF-8)"),
    content_type: str = Header(default=""),
    content_length: int | None = Header(default=None),
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> Job:
    """The request body is the video file itself (not a multipart form).

    This way the user is authenticated before any of the body is read, and the size
    limit applies while the file streams to disk.
    """
    settings = get_settings()
    too_large = HTTPException(
        status.HTTP_413_CONTENT_TOO_LARGE,
        f"The file is too large. The limit is {settings.max_video_size_mb} MB.",
    )
    if content_length is not None and content_length > settings.max_video_size_bytes:
        raise too_large
    body = request.stream()
    try:
        return await video_service.store_upload(
            db, settings, user.id, unquote(x_filename), content_type, body
        )
    except video_service.UploadTooLargeError:
        raise too_large from None
    except InvalidVideoError as error:
        await _read_rest(body, settings.max_video_size_bytes)
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, str(error)) from None
    except ClientDisconnect:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "The upload was interrupted.") from None
    except OSError:
        logger.exception("Could not store an upload")
        await _read_rest(body, settings.max_video_size_bytes)
        raise HTTPException(
            status.HTTP_500_INTERNAL_SERVER_ERROR, "The file could not be saved."
        ) from None


# ---------- one video: access links, playback, files, deletion ----------
# Every endpoint below loads the video through its owner (a missing video and someone else's
# video both give 404) and only serves files from paths built by the server.

def _owned(db: Session, user: User, video_id: str):
    video = video_service.get_owned_video(db, user.id, video_id)
    if video is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Video not found")
    return video


def _analysis_folder(db: Session, video_id: str):
    """The folder of a completed analysis, or 404."""
    row = db.get(VideoAnalysis, video_id)
    if row is None or row.status != "completed" or not row.artifacts_key:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "No analysis results for this video")
    remote_storage.ensure_local(get_settings(), row.artifacts_key, is_dir=True)
    try:
        return safe_data_path(get_settings(), row.artifacts_key)
    except ValueError:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "No analysis results for this video") from None


@router.post("/{video_id}/access-token", response_model=AccessToken)
def access_token(
    video_id: str, user: User = Depends(get_current_user), db: Session = Depends(get_db)
) -> AccessToken:
    """A short-lived token for this video's playback and download URLs (`?token=`)."""
    _owned(db, user, video_id)
    minutes = get_settings().asset_token_expire_minutes
    token = create_asset_token(user.id, video_id, timedelta(minutes=minutes))
    return AccessToken(token=token, expires_in=minutes * 60)


@router.get("/{video_id}/stream")
def stream_original(
    video_id: str, request: Request, user: User = Depends(get_video_asset_user),
    db: Session = Depends(get_db),
):
    """The original upload, with HTTP Range support for seeking."""
    video = _owned(db, user, video_id)
    remote_storage.ensure_local(get_settings(), video.storage_key)
    try:
        path = safe_data_path(get_settings(), video.storage_key)
    except ValueError:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "File not found") from None
    return file_response(request, path, video.content_type)


@router.get("/{video_id}/highlight")
def stream_highlight(
    video_id: str, request: Request, user: User = Depends(get_video_asset_user),
    db: Session = Depends(get_db),
):
    _owned(db, user, video_id)
    return file_response(request, _analysis_folder(db, video_id) / "highlight.mp4", "video/mp4")


@router.get("/{video_id}/keyframes/{index}")
def keyframe(
    video_id: str, index: int, request: Request, user: User = Depends(get_video_asset_user),
    db: Session = Depends(get_db),
):
    _owned(db, user, video_id)
    if not 0 <= index < 1000:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "File not found")
    return file_response(request, _analysis_folder(db, video_id) / "keyframes" / f"{index:02d}.jpg",
                         "image/jpeg")


@router.get("/{video_id}/download/{kind}")
def download(
    video_id: str, kind: Literal["original", "transcript", "summary", "highlight"],
    request: Request, user: User = Depends(get_video_asset_user), db: Session = Depends(get_db),
):
    """Download the original, the transcript (.txt), the summary (.txt) or the highlight (.mp4)."""
    video = _owned(db, user, video_id)
    stem = video.original_filename.rsplit(".", 1)[0] or "video"
    if kind == "original":
        remote_storage.ensure_local(get_settings(), video.storage_key)
        path = safe_data_path(get_settings(), video.storage_key)
        return file_response(request, path, video.content_type, video.original_filename)
    folder = _analysis_folder(db, video_id)
    files = {"transcript": ("transcript.txt", "text/plain; charset=utf-8", f"{stem}-transcript.txt"),
             "summary": ("summary.txt", "text/plain; charset=utf-8", f"{stem}-summary.txt"),
             "highlight": ("highlight.mp4", "video/mp4", f"{stem}-highlight.mp4")}
    name, media_type, download_name = files[kind]
    return file_response(request, folder / name, media_type, download_name)


@router.delete("/{video_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_video(
    video_id: str, user: User = Depends(get_current_user), db: Session = Depends(get_db)
) -> Response:
    """Delete the video, its job, analysis and every stored file (original, frames, outputs)."""
    if not video_service.delete_video(db, get_settings(), user.id, video_id):
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Video not found")
    return Response(status_code=status.HTTP_204_NO_CONTENT)
