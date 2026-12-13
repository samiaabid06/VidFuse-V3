from datetime import datetime
from typing import Literal

from pydantic import BaseModel

from app.schemas.job import _FromDatabase


class Reason(BaseModel):
    signal: str
    label: str
    value: float  # 0 to 1, this signal's contribution to the moment's score


class Moment(BaseModel):
    index: int
    start: float
    end: float
    score: float
    reasons: list[Reason]
    has_keyframe: bool


class TranscriptSegment(BaseModel):
    start: float
    end: float
    text: str


class Transcript(BaseModel):
    status: Literal["ok", "no_speech", "no_audio", "failed"]
    language: str | None
    segments: list[TranscriptSegment]


class AnalysisResult(_FromDatabase):
    status: Literal["queued", "processing", "completed", "failed"]
    stage: str | None
    error_message: str | None
    finished_at: datetime | None
    scoring_method: Literal["model", "heuristic"] | None
    scoring_note: str | None
    transcript_status: Literal["ok", "no_speech", "no_audio", "failed"] | None
    transcript_language: str | None
    summary_text: str | None
    summary_note: str | None
    moments: list[Moment]
    has_highlight: bool
    highlight_duration_seconds: float | None
    warnings: list[str]
    extractor: dict | None


class AccessToken(BaseModel):
    token: str
    expires_in: int  # seconds


class Capabilities(BaseModel):
    enabled: bool
    libraries_installed: bool
    missing_libraries: list[str]
    # True when a trained model checkpoint exists; otherwise scoring is the unsupervised heuristic.
    trained_checkpoint: bool
