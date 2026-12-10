"""SQLAlchemy engine construction with read-only and timeout guarantees."""

from __future__ import annotations

import logging
from pathlib import Path

from sqlalchemy import Engine, create_engine, text
from sqlalchemy.engine import URL, make_url

logger = logging.getLogger(__name__)

_DIALECT_ALIASES = {
    "postgresql": "postgres",
    "postgres": "postgres",
    "sqlite": "sqlite",
    "mysql": "mysql",
    "mariadb": "mysql",
}


def is_sqlite(db_url: str | URL) -> bool:
    """Return ``True`` when the URL points at a SQLite database."""
    url = make_url(str(db_url)) if not isinstance(db_url, URL) else db_url
    return url.get_backend_name() == "sqlite"


def _sqlite_readonly_url(db_url: str) -> str:
    """Build a ``mode=ro`` URI URL for a SQLite database file.

    In-memory databases cannot be opened read-only, so they are returned
    unchanged (used by tests only).
    """
    url = make_url(db_url)
    database = url.database or ""
    if not database or database == ":memory:":
        return db_url

    path = Path(database).expanduser()
    if not path.is_absolute():
        path = Path.cwd() / path
    return f"sqlite:///file:{path.as_posix()}?mode=ro&uri=true"


def make_engine(
    db_url: str,
    *,
    read_only: bool = True,
    timeout_seconds: float = 10.0,
    echo: bool = False,
) -> Engine:
    """Create a SQLAlchemy engine, read-only by default.

    Args:
        db_url: SQLAlchemy database URL.
        read_only: For SQLite, open the file in URI ``mode=ro``. PostgreSQL
            read-only enforcement happens per transaction in the executor.
        timeout_seconds: Connection / lock timeout used by the driver.
        echo: Forward SQL statements to the logger (debugging only).
    """
    url = make_url(db_url)
    backend = url.get_backend_name()

    if backend == "sqlite":
        target = _sqlite_readonly_url(db_url) if read_only else db_url
        engine = create_engine(
            target,
            connect_args={
                "timeout": float(timeout_seconds),
                "check_same_thread": False,
            },
            echo=echo,
            future=True,
        )
    else:
        connect_args: dict[str, object] = {}
        if backend in {"postgresql", "postgres"}:
            connect_args["connect_timeout"] = max(1, int(timeout_seconds))
        engine = create_engine(
            url,
            pool_pre_ping=True,
            connect_args=connect_args,
            echo=echo,
            future=True,
        )

    logger.debug("Created %s engine for %s", backend, _mask_url(url))
    return engine


def sqlglot_dialect(engine: Engine, override: str | None = None) -> str:
    """Map a SQLAlchemy dialect name to a sqlglot dialect name."""
    if override:
        return override
    name = engine.dialect.name
    return _DIALECT_ALIASES.get(name, name)


def check_connection(engine: Engine) -> bool:
    """Return ``True`` when ``SELECT 1`` succeeds."""
    try:
        with engine.connect() as connection:
            connection.execute(text("SELECT 1"))
        return True
    except Exception:  # pragma: no cover - defensive connectivity probe
        logger.exception("Database connectivity check failed")
        return False


def _mask_url(url: URL) -> str:
    """Hide credentials before a URL is written to logs."""
    if url.password:
        return str(url.set(password="***"))
    return str(url)
