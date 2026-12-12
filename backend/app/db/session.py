"""Database engine and sessions.

- Engine: manages a *pool* of open connections to Postgres (opening one is slow,
  so we reuse them). Created once per process.
- Session: a unit of work. You add/change objects, then commit() saves them all
  in one transaction, or rollback() discards them.
"""

from collections.abc import Iterator
from functools import lru_cache

from sqlalchemy import Engine, create_engine
from sqlalchemy.orm import Session, sessionmaker

from app.core.config import get_settings


@lru_cache
def get_engine() -> Engine:
    settings = get_settings()
    return create_engine(
        settings.database_url,
        pool_pre_ping=True,  # test each pooled connection before use; survives DB restarts
        echo=settings.db_echo,
    )


@lru_cache
def get_session_factory() -> sessionmaker[Session]:
    return sessionmaker(bind=get_engine(), autoflush=False, expire_on_commit=False)


def get_db() -> Iterator[Session]:
    """FastAPI dependency: one session per request, always closed afterwards.

    Usage in a route:  def my_route(db: Annotated[Session, Depends(get_db)]): ...
    """
    with get_session_factory()() as session:
        yield session
