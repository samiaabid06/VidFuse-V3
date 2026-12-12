from datetime import datetime

from sqlalchemy import JSON, Boolean, DateTime, Float, ForeignKey, String
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base
from app.models.user import utc_now


class VideoMedia(Base):
    """Result of processing one video. Frame images and lists live under DATA_DIR."""

    __tablename__ = "video_media"

    video_id: Mapped[str] = mapped_column(
        ForeignKey("videos.id", ondelete="CASCADE"), primary_key=True
    )
    width: Mapped[int]  # as displayed, after applying rotation
    height: Mapped[int]
    rotation: Mapped[int]
    fps: Mapped[float] = mapped_column(Float)
    frame_count: Mapped[int]
    duration_seconds: Mapped[float] = mapped_column(Float)
    video_codec: Mapped[str] = mapped_column(String(50))
    audio_codec: Mapped[str | None] = mapped_column(String(50))
    has_audio: Mapped[bool] = mapped_column(Boolean)
    sampled_frame_count: Mapped[int]
    scene_count: Mapped[int]
    # Folder relative to DATA_DIR. Server-side only.
    artifacts_key: Mapped[str] = mapped_column(String(255))
    # Tool versions and settings used, so a result can be reproduced.
    extractor: Mapped[dict] = mapped_column(JSON)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)
