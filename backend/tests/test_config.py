import pytest
from pydantic import ValidationError

from app.core.config import Settings

ENV_NAMES = ["APP_ENV", "CORS_ORIGINS", "DATABASE_URL", "TEST_DATABASE_URL"]


@pytest.fixture(autouse=True)
def clean_environment(monkeypatch):
    for name in ENV_NAMES:
        monkeypatch.delenv(name, raising=False)


def test_defaults_use_sqlite_and_development():
    settings = Settings(_env_file=None)
    assert settings.app_env == "development"
    assert settings.database_url.startswith("sqlite:///")
    assert settings.test_database_url.startswith("sqlite:///")
    assert settings.cors_origins == ["http://localhost:5173"]


def test_loads_env_file_and_ignores_future_variables(tmp_path):
    env_file = tmp_path / ".env"
    env_file.write_text(
        "APP_ENV=test\n"
        "DATABASE_URL=sqlite:///./data/other.sqlite\n"
        "JWT_SECRET_KEY=not-used-yet\n"  # belongs to a later phase; must not break loading
    )
    settings = Settings(_env_file=env_file)
    assert settings.app_env == "test"
    assert settings.database_url == "sqlite:///./data/other.sqlite"


def test_environment_variable_overrides_env_file(tmp_path, monkeypatch):
    env_file = tmp_path / ".env"
    env_file.write_text("DATABASE_URL=sqlite:///./data/from_file.sqlite\n")
    monkeypatch.setenv("DATABASE_URL", "sqlite:///./data/from_env.sqlite")
    assert Settings(_env_file=env_file).database_url.endswith("from_env.sqlite")


def test_cors_origins_are_split_from_comma_separated_text(monkeypatch):
    monkeypatch.setenv("CORS_ORIGINS", "http://a.example, http://b.example")
    assert Settings(_env_file=None).cors_origins == ["http://a.example", "http://b.example"]


def test_wildcard_cors_origin_is_rejected(monkeypatch):
    monkeypatch.setenv("CORS_ORIGINS", "*")
    with pytest.raises(ValidationError):
        Settings(_env_file=None)


def test_invalid_database_url_is_rejected(monkeypatch):
    monkeypatch.setenv("DATABASE_URL", "this is not a url")
    with pytest.raises(ValidationError):
        Settings(_env_file=None)


def test_invalid_app_env_is_rejected(monkeypatch):
    monkeypatch.setenv("APP_ENV", "staging")
    with pytest.raises(ValidationError):
        Settings(_env_file=None)


@pytest.mark.parametrize("given", [
    "postgres://u:p@db.example:5432/vidfuse",
    "postgresql://u:p@db.example:5432/vidfuse",
])
def test_provider_postgres_urls_use_the_installed_psycopg_driver(monkeypatch, given):
    monkeypatch.setenv("DATABASE_URL", given)
    url = Settings(_env_file=None).database_url
    assert url == "postgresql+psycopg://u:p@db.example:5432/vidfuse"


def test_explicit_postgres_driver_is_kept(monkeypatch):
    monkeypatch.setenv("DATABASE_URL", "postgresql+psycopg://u:p@db.example/vidfuse")
    assert Settings(_env_file=None).database_url == "postgresql+psycopg://u:p@db.example/vidfuse"
