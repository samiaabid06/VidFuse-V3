from datetime import datetime

from sqlalchemy import JSON, CheckConstraint, DateTime, Float, ForeignKey, Index, String, Text
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base
from app.models.user import utc_now


class AnalysisStatus:
    QUEUED = "queued"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"


class VideoAnalysis(Base):
    """AI analysis of one processed video: transcript, summary, important moments, highlight.

    Separate from the media job on purpose: a job can be `completed` (media processed) while
    the analysis is still queued, running, or failed. Big files live under DATA_DIR.
    """

    __tablename__ = "video_analysis"
    __table_args__ = (
        CheckConstraint(
            "status IN ('queued', 'processing', 'completed', 'failed')",
            name="ck_video_analysis_status",
        ),
        Index("ix_video_analysis_status_created_at", "status", "created_at"),
    )

    video_id: Mapped[str] = mapped_column(
        ForeignKey("videos.id", ondelete="CASCADE"), primary_key=True
    )
    status: Mapped[str] = mapped_column(String(16), default=AnalysisStatus.QUEUED)
    stage: Mapped[str | None] = mapped_column(String(50))
    error_message: Mapped[str | None] = mapped_column(Text)
    attempts: Mapped[int] = mapped_column(default=0)
    worker_id: Mapped[str | None] = mapped_column(String(100))
    heartbeat_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, onupdate=utc_now
    )
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))

    # --- results, set when status is "completed" ---
    # "model" (trained checkpoint) or "heuristic" (unsupervised, no checkpoint was available)
    scoring_method: Mapped[str | None] = mapped_column(String(20))
    # ok | no_speech | no_audio | failed
    transcript_status: Mapped[str | None] = mapped_column(String(20))
    transcript_language: Mapped[str | None] = mapped_column(String(20))
    summary_text: Mapped[str | None] = mapped_column(Text)
    # Why there is no summary (e.g. no speech), or None
    summary_note: Mapped[str | None] = mapped_column(Text)
    moments: Mapped[list | None] = mapped_column(JSON)
    highlight_duration_seconds: Mapped[float | None] = mapped_column(Float)
    warnings: Mapped[list | None] = mapped_column(JSON)
    # Folder relative to DATA_DIR. Server-side only.
    artifacts_key: Mapped[str | None] = mapped_column(String(255))
    # Model names, versions and settings used, so a result can be reproduced.
    extractor: Mapped[dict | None] = mapped_column(JSON)
