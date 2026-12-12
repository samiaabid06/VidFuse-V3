import os
import secrets

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.engine import make_url

# Must run before the app is imported (settings are read once at import time).
# A random secret per test run: nothing secret lives in the source code, and the
# developer's real JWT_SECRET_KEY from .env is never used by tests.
os.environ["JWT_SECRET_KEY"] = secrets.token_urlsafe(48)
os.environ["JWT_ALGORITHM"] = "HS256"
os.environ["ACCESS_TOKEN_EXPIRE_MINUTES"] = "15"
# Tests run the worker themselves, against the test database.
os.environ["WORKER_AUTOSTART"] = "false"

from app.core.config import get_settings  # noqa: E402
from app.db.base import Base  # noqa: E402
from app.db.session import create_db_engine, create_session_factory, get_db  # noqa: E402
from app.main import app  # noqa: E402
from app import models as _models  # noqa: E402, F401  (registers tables on Base.metadata)


@pytest.fixture(scope="session")
def test_engine():
    """Engine for TEST_DATABASE_URL. Tests never touch the development database."""
    url = make_url(get_settings().test_database_url)
    if url.get_backend_name() != "sqlite":
        pytest.exit("TEST_DATABASE_URL must be a SQLite URL (ENV-CONTRACT.md, section F)")
    engine = create_db_engine(url)
    yield engine
    engine.dispose()


@pytest.fixture
def data_dir(tmp_path, monkeypatch):
    """Uploads go to a temporary folder with known limits, whatever .env says."""
    settings = get_settings()
    path = tmp_path / "data"
    monkeypatch.setattr(settings, "data_dir", str(path))
    monkeypatch.setattr(settings, "max_video_size_mb", 1)
    monkeypatch.setattr(settings, "max_video_duration_seconds", 900)
    monkeypatch.setattr(settings, "job_stale_after_seconds", 300)
    monkeypatch.setattr(settings, "job_max_attempts", 3)
    for name, value in {
        "ffmpeg_path": None,
        "media_command_timeout_seconds": 120,
        "max_video_pixels": 4096 * 2160,
        "frame_sample_interval_seconds": 1.0,
        "frame_max_width": 640,
        "scene_detection_threshold": 27.0,
        "scene_min_length_seconds": 0.6,
    }.items():
        monkeypatch.setattr(settings, name, value)
    return path


@pytest.fixture
def client(test_engine, data_dir):
    """TestClient on a fresh, empty set of tables for every test."""
    Base.metadata.drop_all(test_engine)
    Base.metadata.create_all(test_engine)
    session_factory = create_session_factory(test_engine)

    def override_get_db():
        db = session_factory()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = override_get_db
    with TestClient(app) as test_client:
        yield test_client
    app.dependency_overrides.clear()
    Base.metadata.drop_all(test_engine)


@pytest.fixture
def db_session(client, test_engine):
    """A session on the same test database, for asserting what is really stored."""
    session = create_session_factory(test_engine)()
    yield session
    session.close()
