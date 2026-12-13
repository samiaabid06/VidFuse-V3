from datetime import datetime, timezone
from typing import Literal

from pydantic import BaseModel, ConfigDict, field_validator


class _FromDatabase(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    @field_validator("*")
    @classmethod
    def assume_utc(cls, value):
        # SQLite returns naive datetimes; they were stored as UTC.
        if isinstance(value, datetime) and value.tzinfo is None:
            return value.replace(tzinfo=timezone.utc)
        return value


class VideoPublic(_FromDatabase):
    """What the API returns about a video. No storage path."""

    id: str
    original_filename: str
    content_type: str
    size_bytes: int
    duration_seconds: float
    created_at: datetime


class AnalysisState(_FromDatabase):
    """Progress of the AI analysis, which is separate from the media job's own status."""

    status: Literal["queued", "processing", "completed", "failed"]
    stage: str | None
    error_message: str | None
    finished_at: datetime | None


class JobPublic(_FromDatabase):
    id: str
    status: Literal["queued", "processing", "completed", "failed"]
    stage: str | None
    error_message: str | None
    attempts: int
    created_at: datetime
    updated_at: datetime
    started_at: datetime | None
    finished_at: datetime | None
    video: VideoPublic
    # None until media processing has finished (or when AI analysis is turned off).
    analysis: AnalysisState | None = None


class Scene(BaseModel):
    index: int
    start: float
    end: float


class SampledFrame(BaseModel):
    index: int
    time: float


class MediaResult(_FromDatabase):
    """What processing measured and extracted. No file paths."""

    width: int
    height: int
    rotation: int
    fps: float
    frame_count: int
    duration_seconds: float
    video_codec: str
    audio_codec: str | None
    has_audio: bool
    sampled_frame_count: int
    scene_count: int
    extractor: dict
    frames: list[SampledFrame]
    scenes: list[Scene]


class JobList(BaseModel):
    items: list[JobPublic]
    total: int
    worker_running: bool


class UploadLimits(BaseModel):
    max_size_bytes: int
    max_duration_seconds: int
    allowed_extensions: list[str]
