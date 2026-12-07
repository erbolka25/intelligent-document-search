"""Engine creation and programmatic Alembic upgrades."""

from __future__ import annotations

from pathlib import Path

from sqlalchemy import Engine, create_engine

MIGRATIONS_DIR = Path(__file__).parent / "migrations"


def sqlalchemy_url(url: str) -> str:
    """postgres:// or postgresql:// (as Neon shows it) -> the psycopg 3 driver URL."""
    for prefix in ("postgres://", "postgresql://"):
        if url.startswith(prefix):
            return "postgresql+psycopg://" + url[len(prefix) :]
    return url


def create_db_engine(url: str, pool_size: int = 5) -> Engine:
    return create_engine(
        sqlalchemy_url(url),
        pool_size=pool_size,
        # Neon suspends idle compute and drops connections: test each one before use.
        pool_pre_ping=True,
        pool_recycle=300,
        # Server-side prepared statements do not survive a transaction-mode pooler
        # (Neon's "-pooler" host), so psycopg never prepares.
        connect_args={"prepare_threshold": None, "connect_timeout": 30},
    )


def run_migrations(url: str, revision: str = "head") -> None:
    """Apply the Alembic migrations to ``url`` (what ``alembic upgrade head`` does)."""
    from alembic import command
    from alembic.config import Config

    config = Config()
    config.set_main_option("script_location", str(MIGRATIONS_DIR))
    # Passed as an attribute, not a config option: a URL-encoded password contains "%",
    # which the ini interpolation would misread.
    config.attributes["database_url"] = url
    command.upgrade(config, revision)
