"""Alembic environment: runs for every `alembic ...` command.

Customised for DocuMind:
- The database URL comes from app settings (.env), never from alembic.ini,
  so no password is ever stored in a committed file.
- target_metadata points at our models, enabling `alembic revision --autogenerate`.
- Tests can hand in their own connection (to the test database) via
  config.attributes["connection"].
"""

from logging.config import fileConfig

from sqlalchemy import create_engine, pool

from alembic import context
from app.core.config import get_settings
from app.db.base import Base
import app.models  # noqa: F401  (registers all tables on Base.metadata)

config = context.config
target_metadata = Base.metadata

# Connection supplied by the test suite, if any.
external_connection = config.attributes.get("connection")

# Configure logging from alembic.ini only for command-line use.
# disable_existing_loggers=False keeps the app's own loggers working.
if config.config_file_name is not None and external_connection is None:
    fileConfig(config.config_file_name, disable_existing_loggers=False)


def run_migrations_offline() -> None:
    """`alembic upgrade head --sql`: print the SQL instead of running it."""
    context.configure(
        url=get_settings().database_url.render_as_string(hide_password=True),
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
    )
    with context.begin_transaction():
        context.run_migrations()


def run_migrations_with(connection) -> None:
    context.configure(connection=connection, target_metadata=target_metadata)
    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    """Connect to the database and apply migrations."""
    if external_connection is not None:
        run_migrations_with(external_connection)
        return

    engine = create_engine(get_settings().database_url, poolclass=pool.NullPool)
    with engine.connect() as connection:
        run_migrations_with(connection)


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
