from __future__ import annotations

import os
import sys
from logging.config import fileConfig
from pathlib import Path

from alembic import context
from sqlalchemy import create_engine

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from packages.db.models import Base  # noqa: E402
from packages.settings import get_settings  # noqa: E402

config = context.config
if config.config_file_name is not None:
    fileConfig(config.config_file_name)

target_metadata = Base.metadata


def _database_url() -> str:
    url = os.environ.get("DATABASE_URL") or get_settings().database_url
    # Resolve relative sqlite paths against the project root and ensure the
    # target directory exists (mirrors packages/db/session.py).
    if url.startswith("sqlite:///") and not url.startswith("sqlite:///:memory:"):
        raw = url[len("sqlite:///"):]
        if raw and not raw.startswith("/"):
            resolved = (Path(__file__).resolve().parent.parent / raw).resolve()
            resolved.parent.mkdir(parents=True, exist_ok=True)
            url = f"sqlite:///{resolved}"
    return url


def run_migrations_offline() -> None:
    context.configure(
        url=_database_url(),
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
    )
    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    engine = create_engine(_database_url())
    with engine.connect() as connection:
        context.configure(connection=connection, target_metadata=target_metadata)
        with context.begin_transaction():
            context.run_migrations()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
