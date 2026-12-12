import uuid
from datetime import datetime

from sqlalchemy import BigInteger, DateTime, Float, ForeignKey, String
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base
from app.models.user import utc_now


def new_id() -> str:
    """Random, unguessable identifier (32 hex characters)."""
    return uuid.uuid4().hex


class Video(Base):
    """Metadata of an uploaded video. The bytes live on disk, never in the database."""

    __tablename__ = "videos"

    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=new_id)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), index=True)
    # For display only. It is never used to build a path.
    original_filename: Mapped[str] = mapped_column(String(255))
    content_type: Mapped[str] = mapped_column(String(100))
    size_bytes: Mapped[int] = mapped_column(BigInteger)
    # As declared in the container header; the media pipeline will measure it properly.
    duration_seconds: Mapped[float] = mapped_column(Float)
    # Path relative to DATA_DIR. Server-side only: no API response includes it.
    storage_key: Mapped[str] = mapped_column(String(255), unique=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)
