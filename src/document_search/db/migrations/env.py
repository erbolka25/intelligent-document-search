"""Alembic environment: the URL comes from the caller (run_migrations) or DATABASE_URL."""

from __future__ import annotations

from alembic import context

from document_search.db.engine import create_db_engine, sqlalchemy_url
from document_search.db.models import Base

config = context.config
target_metadata = Base.metadata


def _database_url() -> str:
    url = config.attributes.get("database_url")
    if not url:
        from document_search.config import Settings

        secret = Settings().database_url
        url = secret.get_secret_value() if secret else ""
    if not url:
        raise RuntimeError(
            "DATABASE_URL is not set (see docs/CONFIGURATION.md, 'PostgreSQL storage')."
        )
    return url


def run_migrations_offline() -> None:
    context.configure(
        url=sqlalchemy_url(_database_url()),
        target_metadata=target_metadata,
        literal_binds=True,
    )
    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    engine = create_db_engine(_database_url(), pool_size=1)
    try:
        with engine.connect() as connection:
            context.configure(connection=connection, target_metadata=target_metadata)
            with context.begin_transaction():
                context.run_migrations()
    finally:
        engine.dispose()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
