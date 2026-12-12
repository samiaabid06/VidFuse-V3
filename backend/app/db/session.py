"""Database engine and session handling (SQLAlchemy 2.x)."""

from collections.abc import Iterator
from pathlib import Path

from sqlalchemy import Engine, create_engine, event
from sqlalchemy.engine import URL, make_url
from sqlalchemy.orm import Session, sessionmaker

from app.core.config import PROJECT_ROOT, get_settings


def create_db_engine(url: str | URL) -> Engine:
    """Create an engine. For file-based SQLite, relative paths are resolved
    from the repository root and the parent folder is created if missing."""
    db_url = make_url(url)
    connect_args: dict = {}

    if db_url.get_backend_name() == "sqlite":
        connect_args["check_same_thread"] = False  # FastAPI uses threads
        if db_url.database and db_url.database != ":memory:":
            path = Path(db_url.database)
            if not path.is_absolute():
                path = PROJECT_ROOT / path
            path.parent.mkdir(parents=True, exist_ok=True)
            db_url = db_url.set(database=str(path))

    engine = create_engine(db_url, connect_args=connect_args, pool_pre_ping=True)

    if engine.dialect.name == "sqlite":

        @event.listens_for(engine, "connect")
        def enable_foreign_keys(dbapi_connection, _record):
            # SQLite ignores foreign keys unless this is switched on per connection.
            cursor = dbapi_connection.cursor()
            cursor.execute("PRAGMA foreign_keys=ON")
            cursor.close()

    return engine


def create_session_factory(engine: Engine) -> sessionmaker[Session]:
    return sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)


engine = create_db_engine(get_settings().database_url)
SessionLocal = create_session_factory(engine)


def get_db() -> Iterator[Session]:
    """FastAPI dependency: one session per request, always closed."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
