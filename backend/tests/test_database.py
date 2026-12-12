from pathlib import Path

from sqlalchemy import text

from app.core.config import PROJECT_ROOT
from app.db.session import create_db_engine


def test_test_database_answers_a_query(test_engine):
    with test_engine.connect() as connection:
        assert connection.execute(text("SELECT 1")).scalar() == 1


def test_sqlite_foreign_keys_are_enabled(test_engine):
    with test_engine.connect() as connection:
        assert connection.execute(text("PRAGMA foreign_keys")).scalar() == 1


def test_missing_parent_folder_is_created(tmp_path):
    db_file = tmp_path / "nested" / "folder" / "x.sqlite"
    engine = create_db_engine(f"sqlite:///{db_file}")
    with engine.connect() as connection:
        connection.execute(text("SELECT 1"))
    engine.dispose()
    assert db_file.exists()


def test_relative_sqlite_path_resolves_from_repository_root():
    engine = create_db_engine("sqlite:///./data/relative_path_check.sqlite")  # not connected, no file created
    assert Path(engine.url.database) == PROJECT_ROOT / "data" / "relative_path_check.sqlite"
    engine.dispose()
