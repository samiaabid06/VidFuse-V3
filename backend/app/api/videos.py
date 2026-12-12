import logging
from urllib.parse import unquote

from fastapi import APIRouter, Depends, Header, HTTPException, Request, status
from sqlalchemy.orm import Session
from starlette.requests import ClientDisconnect

from app.api.deps import get_current_user
from app.core.config import get_settings
from app.db.session import get_db
from app.models import Job, User
from app.schemas.job import JobPublic, UploadLimits
from app.services import video_service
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
    try:
        return await video_service.store_upload(
            db, settings, user.id, unquote(x_filename), content_type, request.stream()
        )
    except video_service.UploadTooLargeError:
        raise too_large from None
    except InvalidVideoError as error:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, str(error)) from None
    except ClientDisconnect:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "The upload was interrupted.") from None
    except OSError:
        logger.exception("Could not store an upload")
        raise HTTPException(
            status.HTTP_500_INTERNAL_SERVER_ERROR, "The file could not be saved."
        ) from None
