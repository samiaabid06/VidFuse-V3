import os
import sqlite3
import subprocess
import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[1]


def run_alembic(database_file: Path, *args: str) -> subprocess.CompletedProcess:
    env = {**os.environ, "DATABASE_URL": f"sqlite:///{database_file}"}
    return subprocess.run(
        [sys.executable, "-m", "alembic", *args],
        cwd=BACKEND_DIR, env=env, capture_output=True, text=True, timeout=120,
    )


def test_upgrade_and_downgrade_on_a_temporary_sqlite_database(tmp_path):
    db_file = tmp_path / "migration_test.sqlite"

    upgrade = run_alembic(db_file, "upgrade", "head")
    assert upgrade.returncode == 0, upgrade.stderr

    with sqlite3.connect(db_file) as connection:
        version = connection.execute("SELECT version_num FROM alembic_version").fetchall()
    assert len(version) == 1

    current = run_alembic(db_file, "current")
    assert current.returncode == 0 and "(head)" in current.stdout + current.stderr

    downgrade = run_alembic(db_file, "downgrade", "base")
    assert downgrade.returncode == 0, downgrade.stderr


def test_models_match_migrations(tmp_path):
    """`alembic check` fails if the models differ from what the migrations create."""
    db_file = tmp_path / "check_test.sqlite"
    assert run_alembic(db_file, "upgrade", "head").returncode == 0
    check = run_alembic(db_file, "check")
    assert check.returncode == 0, check.stdout + check.stderr


def test_users_table_migration_up_and_down(tmp_path):
    db_file = tmp_path / "users_migration_test.sqlite"

    def read_schema():
        with sqlite3.connect(db_file) as connection:
            tables = {r[0] for r in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            columns = {r[1] for r in connection.execute("PRAGMA table_info(users)")}
            indexes = connection.execute("PRAGMA index_list(users)").fetchall()
        return tables, columns, indexes

    assert run_alembic(db_file, "upgrade", "head").returncode == 0
    tables, columns, indexes = read_schema()
    assert "users" in tables
    assert columns == {"id", "name", "email", "hashed_password", "is_active", "created_at", "updated_at"}
    unique_indexes = [row[1] for row in indexes if row[2] == 1]  # row[2] is the "unique" flag
    assert "ix_users_email" in unique_indexes

    # Back to the Phase 1 baseline: the users table goes away, the baseline stays applied.
    assert run_alembic(db_file, "downgrade", "c9c5116d8dc3").returncode == 0
    tables, _, _ = read_schema()
    assert "users" not in tables and "alembic_version" in tables

    assert run_alembic(db_file, "upgrade", "head").returncode == 0
    assert "users" in read_schema()[0]


def test_upload_tables_migration_keeps_existing_users(tmp_path):
    """Upgrading a Phase 2 database must not touch the accounts already in it."""
    db_file = tmp_path / "phase4_migration_test.sqlite"
    assert run_alembic(db_file, "upgrade", "dded09bcbc2f").returncode == 0
    connection = sqlite3.connect(db_file)
    with connection:
        connection.execute(
            "INSERT INTO users (name, email, hashed_password, created_at, updated_at) "
            "VALUES ('A', 'a@example.com', 'x', '2026-01-01', '2026-01-01')"
        )

    def tables():
        return {r[0] for r in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")}

    for command in (("upgrade", "head"), ("downgrade", "dded09bcbc2f"), ("upgrade", "head")):
        result = run_alembic(db_file, *command)
        assert result.returncode == 0, result.stderr
        assert connection.execute("SELECT email FROM users").fetchall() == [("a@example.com",)]
    assert {"videos", "jobs"} <= tables()
    connection.close()
