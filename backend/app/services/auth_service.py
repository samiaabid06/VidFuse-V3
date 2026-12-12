"""Authentication business logic. No HTTP code here: routes translate the
exceptions below into status codes."""

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.core.security import (
    dummy_password_hash,
    hash_password,
    password_needs_rehash,
    verify_password,
)
from app.models import User


class EmailAlreadyRegisteredError(Exception):
    pass


class InactiveUserError(Exception):
    pass


def get_user_by_email(db: Session, email: str) -> User | None:
    return db.scalar(select(User).where(User.email == email))


def get_user_by_id(db: Session, user_id: int) -> User | None:
    return db.get(User, user_id)


def register_user(db: Session, name: str, email: str, password: str) -> User:
    """`email` must already be normalised (the request schema does this)."""
    if get_user_by_email(db, email) is not None:
        raise EmailAlreadyRegisteredError
    user = User(name=name, email=email, hashed_password=hash_password(password))
    db.add(user)
    try:
        db.commit()
    except IntegrityError:  # two requests registered the same email at once
        db.rollback()
        raise EmailAlreadyRegisteredError from None
    db.refresh(user)
    return user


def authenticate_user(db: Session, email: str, password: str) -> User | None:
    """Return the user for correct credentials, None for wrong ones.
    Raises InactiveUserError if the password is right but the account is disabled."""
    user = get_user_by_email(db, email)
    if user is None:
        verify_password(password, dummy_password_hash())  # equalise timing
        return None
    if not verify_password(password, user.hashed_password):
        return None
    if not user.is_active:
        raise InactiveUserError
    if password_needs_rehash(user.hashed_password):
        user.hashed_password = hash_password(password)
        db.commit()
    return user
