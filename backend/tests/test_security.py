"""Password hashing and JWT helpers, tested without HTTP."""

from datetime import datetime, timedelta, timezone

import jwt
import pytest

from app.core.config import get_settings
from app.core.security import (
    create_access_token,
    decode_access_token,
    hash_password,
    password_needs_rehash,
    verify_password,
)


def secret() -> str:
    return get_settings().jwt_secret_key.get_secret_value()


def test_hash_is_argon2id_and_never_the_plaintext():
    hashed = hash_password("Correct-horse-9")
    assert hashed.startswith("$argon2id$")
    assert "Correct-horse-9" not in hashed


def test_verify_password_accepts_right_and_rejects_wrong():
    hashed = hash_password("Correct-horse-9")
    assert verify_password("Correct-horse-9", hashed) is True
    assert verify_password("Wrong-horse-9", hashed) is False


def test_verify_password_returns_false_for_garbage_hash():
    assert verify_password("anything1", "not-a-valid-hash") is False


def test_same_password_gives_different_hashes_because_of_salt():
    assert hash_password("Correct-horse-9") != hash_password("Correct-horse-9")


def test_fresh_hash_does_not_need_rehash():
    assert password_needs_rehash(hash_password("Correct-horse-9")) is False


def test_valid_token_round_trip_and_lifetime():
    token = create_access_token(42)
    claims = jwt.decode(token, secret(), algorithms=["HS256"])
    assert decode_access_token(token) == 42
    assert claims["sub"] == "42"
    assert claims["exp"] - claims["iat"] == get_settings().access_token_expire_minutes * 60


def test_expired_token_is_rejected():
    token = create_access_token(42, expires_delta=timedelta(seconds=-5))
    assert decode_access_token(token) is None


def test_token_signed_with_another_secret_is_rejected():
    forged = jwt.encode(
        {"sub": "42", "iat": datetime.now(timezone.utc), "exp": datetime.now(timezone.utc) + timedelta(minutes=5)},
        "x" * 40, algorithm="HS256",
    )
    assert decode_access_token(forged) is None


def test_token_with_a_different_algorithm_is_rejected():
    other_algorithm = jwt.encode(
        {"sub": "42", "iat": datetime.now(timezone.utc), "exp": datetime.now(timezone.utc) + timedelta(minutes=5)},
        secret(), algorithm="HS512",
    )
    assert decode_access_token(other_algorithm) is None


def test_unsigned_alg_none_token_is_rejected():
    now = datetime.now(timezone.utc)
    unsigned = jwt.encode({"sub": "42", "iat": now, "exp": now + timedelta(minutes=5)}, None, algorithm="none")
    assert decode_access_token(unsigned) is None


@pytest.mark.parametrize("token", ["", "garbage", "a.b.c", "a.b"])
def test_malformed_tokens_are_rejected(token):
    assert decode_access_token(token) is None


def signed(**claims) -> str:
    now = datetime.now(timezone.utc)
    payload = {"sub": "42", "iat": now, "exp": now + timedelta(minutes=5), **claims}
    payload = {key: value for key, value in payload.items() if value is not None}
    return jwt.encode(payload, secret(), algorithm="HS256")


def test_token_without_subject_is_rejected():
    assert decode_access_token(signed(sub=None)) is None


def test_token_without_issued_at_is_rejected():
    assert decode_access_token(signed(iat=None)) is None


def test_token_with_non_numeric_subject_is_rejected():
    assert decode_access_token(signed(sub="not-a-number")) is None


def test_well_formed_token_helper_is_accepted():
    assert decode_access_token(signed()) == 42
