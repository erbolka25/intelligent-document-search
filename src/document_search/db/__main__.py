"""`python -m document_search.db upgrade`: apply the migrations to DATABASE_URL.

The same as `alembic upgrade head` from the project root, but works from an installed
package too (e.g. inside the Docker image, which has no alembic.ini)."""

from __future__ import annotations

import sys

from document_search.config import Settings
from document_search.db.engine import run_migrations


def main(argv: list[str]) -> int:
    if argv[1:] != ["upgrade"]:
        print("usage: python -m document_search.db upgrade", file=sys.stderr)
        return 2
    secret = Settings().database_url
    if secret is None or not secret.get_secret_value():
        print("DATABASE_URL is not set.", file=sys.stderr)
        return 1
    run_migrations(secret.get_secret_value())
    print("Database schema is up to date.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
