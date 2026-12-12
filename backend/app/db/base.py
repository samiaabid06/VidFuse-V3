"""Declarative base for all ORM models.

Alembic reads `Base.metadata`. Models (added from Phase 2) must be imported
somewhere Alembic loads, so that their tables register on this metadata.
"""

from sqlalchemy.orm import DeclarativeBase


class Base(DeclarativeBase):
    pass
