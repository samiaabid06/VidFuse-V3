"""Central, validated application settings (ENV-CONTRACT.md, section B).

Only this module reads configuration. Values come from real environment
variables first, then from the `.env` file in the repository root.
"""

from functools import lru_cache
from pathlib import Path
from typing import Annotated, Literal

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict
from sqlalchemy.engine import make_url
from sqlalchemy.exc import ArgumentError

# backend/app/core/config.py -> three levels up is the repository root.
PROJECT_ROOT = Path(__file__).resolve().parents[3]


class Settings(BaseSettings):
    # extra="ignore": .env also holds variables for later phases (JWT, worker, ...)
    # that this phase does not read yet.
    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
        env_ignore_empty=True,  # "NAME=" in .env means "use the default"
        hide_input_in_errors=True,  # never echo a rejected secret value in an error message
    )

    app_env: Literal["development", "test", "production"] = "development"

    # Comma-separated in .env, e.g. CORS_ORIGINS=http://localhost:5173,http://127.0.0.1:5173
    cors_origins: Annotated[list[str], NoDecode] = ["http://localhost:5173"]

    # Relative SQLite paths are resolved from the repository root (see app/db/session.py).
    database_url: str = "sqlite:///./data/vidfuse.sqlite"
    test_database_url: str = "sqlite:///./data/test.sqlite"

    # --- Authentication (Phase 2) ---
    # No default on purpose: the server refuses to start without a secret (see app/main.py).
    jwt_secret_key: SecretStr | None = None
    jwt_algorithm: Literal["HS256", "HS384", "HS512"] = "HS256"
    access_token_expire_minutes: int = Field(default=15, gt=0, le=1440)

    # --- Uploads and jobs (Phase 4) ---
    # Relative paths are resolved from the repository root (see data_path below).
    data_dir: str = "./data"
    max_video_size_mb: int = Field(default=500, gt=0)
    max_video_duration_seconds: int = Field(default=900, gt=0)
    job_stale_after_seconds: int = Field(default=300, gt=0)
    job_max_attempts: int = Field(default=3, gt=0)

    # --- Media processing (Phase 5) ---
    # The API starts the worker as a separate process. Turn off to run it yourself.
    worker_autostart: bool = True
    worker_poll_interval_seconds: float = Field(default=2, gt=0, le=60)
    ffmpeg_path: str | None = None  # default: ffmpeg and ffprobe found on PATH
    media_command_timeout_seconds: int = Field(default=900, gt=0)
    max_video_pixels: int = Field(default=4096 * 2160, gt=0)
    frame_sample_interval_seconds: float = Field(default=1.0, ge=0.1, le=60)
    frame_max_width: int = Field(default=640, ge=64, le=4096)
    scene_detection_threshold: float = Field(default=27.0, gt=0, le=255)
    scene_min_length_seconds: float = Field(default=0.6, gt=0, le=60)

    # --- AI analysis (transcript, summary, highlights) ---
    # Turn off to keep only media processing (no AI libraries or model downloads needed).
    analysis_enabled: bool = True
    ml_device: Literal["auto", "cpu", "cuda"] = "auto"
    whisper_model_size: Literal["tiny", "base", "small"] = "base"
    whisper_language: str | None = None  # None: detect the spoken language
    clip_model_name: str = "ViT-B-32"
    clip_pretrained: str = "laion2b_s34b_b79k"
    text_model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    # Trained model checkpoint. None: DATA_DIR/checkpoints/vidfuse.pt. Missing file means the
    # unsupervised heuristic is used and the result says so.
    checkpoint_path: str | None = None
    summary_budget_ratio: float = Field(default=0.30, gt=0, le=0.5)  # share of the video kept
    summary_max_sentences: int = Field(default=10, ge=1, le=20)
    segment_max_seconds: float = Field(default=10, ge=1, le=120)  # longest selectable unit
    highlight_min_seconds: float = Field(default=2.0, gt=0, le=60)  # shortest highlight clip
    asset_token_expire_minutes: int = Field(default=10, ge=1, le=120)  # playback/download links

    # --- Remote storage (hosts whose disk is wiped on restart) ---
    # A Hugging Face dataset repository such as "user/vidfuse-storage" that mirrors uploads and
    # results (see app/services/remote_storage.py). None: files live only in DATA_DIR.
    remote_storage_repo: str | None = None

    @property
    def checkpoint_file(self) -> Path:
        if self.checkpoint_path:
            path = Path(self.checkpoint_path)
            return path if path.is_absolute() else PROJECT_ROOT / path
        return self.data_path / "checkpoints" / "vidfuse.pt"

    @property
    def data_path(self) -> Path:
        path = Path(self.data_dir)
        return path if path.is_absolute() else PROJECT_ROOT / path

    @property
    def max_video_size_bytes(self) -> int:
        return self.max_video_size_mb * 1024 * 1024

    @field_validator("jwt_secret_key", mode="before")
    @classmethod
    def blank_secret_means_not_set(cls, value):
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @field_validator("jwt_secret_key")
    @classmethod
    def require_long_secret(cls, value: SecretStr | None) -> SecretStr | None:
        if value is not None and len(value.get_secret_value()) < 32:
            raise ValueError("JWT_SECRET_KEY must be at least 32 characters")
        return value

    @field_validator("cors_origins", mode="before")
    @classmethod
    def split_cors_origins(cls, value):
        if isinstance(value, str):
            return [origin.strip() for origin in value.split(",") if origin.strip()]
        return value

    @field_validator("cors_origins")
    @classmethod
    def reject_wildcard_origin(cls, value: list[str]) -> list[str]:
        if "*" in value:
            raise ValueError("'*' is not allowed; list the exact origins")
        return value

    @field_validator("database_url", "test_database_url", mode="before")
    @classmethod
    def use_installed_postgres_driver(cls, value):
        # Hosting providers (Railway, Render, Heroku...) hand out postgres:// or postgresql://
        # URLs, which SQLAlchemy maps to psycopg2. Only psycopg 3 is installed.
        if isinstance(value, str):
            for prefix in ("postgres://", "postgresql://"):
                if value.startswith(prefix):
                    return "postgresql+psycopg://" + value[len(prefix):]
        return value

    @field_validator("database_url", "test_database_url")
    @classmethod
    def check_database_url(cls, value: str) -> str:
        try:
            make_url(value)
        except ArgumentError as exc:
            raise ValueError("not a valid SQLAlchemy database URL") from exc
        return value


@lru_cache
def get_settings() -> Settings:
    return Settings()
