"""PostgreSQL + pgvector persistence: models, engine and Alembic migrations."""

from document_search.db.engine import create_db_engine, run_migrations, sqlalchemy_url
from document_search.db.models import EMBEDDING_DIM, Base, DocumentChunkRow, DocumentRow, StoreMeta

__all__ = [
    "EMBEDDING_DIM",
    "Base",
    "DocumentChunkRow",
    "DocumentRow",
    "StoreMeta",
    "create_db_engine",
    "run_migrations",
    "sqlalchemy_url",
]
