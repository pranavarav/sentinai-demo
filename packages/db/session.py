"""Engine/session management."""
from __future__ import annotations

from pathlib import Path

from sqlalchemy import create_engine, event, text
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

from packages.settings import PROJECT_ROOT, Settings

from .models import Base

_engine: Engine | None = None
_session_factory: sessionmaker[Session] | None = None


def _make_engine(settings: Settings) -> Engine:
    url = settings.database_url
    kwargs: dict = {"future": True}
    if url.startswith("sqlite"):
        # Resolve relative sqlite paths against the project root and allow the
        # inline worker thread to share the connection pool.
        if ":///" in url and not url.startswith("sqlite:///:memory:"):
            raw_path = url.split(":///", 1)[1]
            if raw_path and not raw_path.startswith("/"):
                resolved = (PROJECT_ROOT / raw_path).resolve()
                resolved.parent.mkdir(parents=True, exist_ok=True)
                url = f"sqlite:///{resolved}"
        kwargs["connect_args"] = {"check_same_thread": False, "timeout": 30}
    engine = create_engine(url, **kwargs)
    if url.startswith("sqlite"):
        @event.listens_for(engine, "connect")
        def _set_sqlite_pragma(dbapi_connection, _record):  # pragma: no cover
            cursor = dbapi_connection.cursor()
            cursor.execute("PRAGMA journal_mode=WAL")
            cursor.execute("PRAGMA busy_timeout=30000")
            cursor.close()
    return engine


def init_db(settings: Settings) -> Engine:
    """Create (or reuse) the engine and ensure the schema exists."""
    global _engine, _session_factory
    if _engine is None:
        _engine = _make_engine(settings)
        _session_factory = sessionmaker(bind=_engine, expire_on_commit=False, future=True)
    Base.metadata.create_all(_engine)
    if _engine.dialect.name == "postgresql":
        with _engine.begin() as conn:
            conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
    return _engine


def get_session() -> Session:
    if _session_factory is None:
        raise RuntimeError("init_db() must be called before get_session()")
    return _session_factory()


def dispose_db() -> None:
    global _engine, _session_factory
    if _engine is not None:
        _engine.dispose()
    _engine = None
    _session_factory = None
