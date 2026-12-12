"""Password hashing (Argon2id) and JWT access tokens.

Pure helper functions: no database access and no HTTP code.
Never log passwords, hashes, tokens or the JWT secret.
"""

from datetime import datetime, timedelta, timezone
from functools import lru_cache

import jwt
from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerificationError

from app.core.config import get_settings

# argon2-cffi's PasswordHasher uses Argon2id with the library's recommended parameters.
_hasher = PasswordHasher()


def hash_password(password: str) -> str:
    return _hasher.hash(password)


def verify_password(password: str, hashed_password: str) -> bool:
    try:
        return _hasher.verify(hashed_password, password)
    except (VerificationError, InvalidHashError):
        return False


def password_needs_rehash(hashed_password: str) -> bool:
    """True if the stored hash uses older parameters than the current defaults."""
    return _hasher.check_needs_rehash(hashed_password)


@lru_cache
def dummy_password_hash() -> str:
    """A valid hash of a random value. Verifying against it when an email is unknown
    keeps login timing similar for existing and non-existing accounts."""
    return _hasher.hash("timing-equalisation-placeholder")


def _secret_key() -> str:
    secret = get_settings().jwt_secret_key
    if secret is None:
        raise RuntimeError("JWT_SECRET_KEY is not set")
    return secret.get_secret_value()


def create_access_token(user_id: int, expires_delta: timedelta | None = None) -> str:
    settings = get_settings()
    now = datetime.now(timezone.utc)
    if expires_delta is None:
        expires_delta = timedelta(minutes=settings.access_token_expire_minutes)
    payload = {"sub": str(user_id), "iat": now, "exp": now + expires_delta}
    return jwt.encode(payload, _secret_key(), algorithm=settings.jwt_algorithm)


def decode_access_token(token: str) -> int | None:
    """Return the user id if the token is valid, otherwise None.

    Checks signature, expiry and that the algorithm is the configured one
    (this blocks "alg: none" and algorithm-switching tricks)."""
    try:
        payload = jwt.decode(
            token,
            _secret_key(),
            algorithms=[get_settings().jwt_algorithm],
            options={"require": ["sub", "exp", "iat"]},
        )
        return int(payload["sub"])
    except (jwt.InvalidTokenError, ValueError, TypeError):
        return None
