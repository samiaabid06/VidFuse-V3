import pytest
from pydantic import ValidationError

from app.core.config import Settings

GOOD_SECRET = "s" * 40


@pytest.fixture(autouse=True)
def clean_environment(monkeypatch):
    for name in ["JWT_SECRET_KEY", "JWT_ALGORITHM", "ACCESS_TOKEN_EXPIRE_MINUTES"]:
        monkeypatch.delenv(name, raising=False)


def test_secret_is_not_set_by_default():
    assert Settings(_env_file=None).jwt_secret_key is None


def test_blank_secret_counts_as_not_set(monkeypatch):
    monkeypatch.setenv("JWT_SECRET_KEY", "   ")
    assert Settings(_env_file=None).jwt_secret_key is None


def test_short_secret_is_rejected_without_echoing_it(monkeypatch):
    monkeypatch.setenv("JWT_SECRET_KEY", "too-short-secret")
    with pytest.raises(ValidationError) as error:
        Settings(_env_file=None)
    assert "too-short-secret" not in str(error.value)


def test_secret_is_hidden_in_repr(monkeypatch):
    monkeypatch.setenv("JWT_SECRET_KEY", GOOD_SECRET)
    settings = Settings(_env_file=None)
    assert GOOD_SECRET not in repr(settings)
    assert settings.jwt_secret_key.get_secret_value() == GOOD_SECRET


def test_defaults_for_algorithm_and_expiry():
    settings = Settings(_env_file=None)
    assert settings.jwt_algorithm == "HS256"
    assert settings.access_token_expire_minutes == 15


@pytest.mark.parametrize("name,value", [("JWT_ALGORITHM", "none"), ("JWT_ALGORITHM", "RS256"),
                                        ("ACCESS_TOKEN_EXPIRE_MINUTES", "0"),
                                        ("ACCESS_TOKEN_EXPIRE_MINUTES", "-5"),
                                        ("ACCESS_TOKEN_EXPIRE_MINUTES", "100000")])
def test_invalid_jwt_settings_are_rejected(monkeypatch, name, value):
    monkeypatch.setenv(name, value)
    with pytest.raises(ValidationError):
        Settings(_env_file=None)
