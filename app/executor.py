"""Query execution with read-only enforcement, timeouts and result capping."""

from __future__ import annotations

import logging
import math
import sqlite3
import time
from dataclasses import dataclass, field
from datetime import date, datetime
from datetime import time as dt_time
from decimal import Decimal
from typing import Any

from sqlalchemy import Engine, text

logger = logging.getLogger(__name__)


class ExecutionError(RuntimeError):
    """Raised when a SQL query fails or exceeds the configured timeout."""


@dataclass(slots=True)
class ExecutionResult:
    """Tabular result of a successful query."""

    columns: list[str] = field(default_factory=list)
    rows: list[list[Any]] = field(default_factory=list)
    row_count: int = 0
    elapsed_ms: float = 0.0
    truncated: bool = False

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe representation."""
        return {
            "columns": self.columns,
            "rows": self.rows,
            "row_count": self.row_count,
            "elapsed_ms": round(self.elapsed_ms, 2),
            "truncated": self.truncated,
        }


class QueryExecutor:
    """Executes validated SQL against SQLite or PostgreSQL safely."""

    def __init__(
        self,
        engine: Engine,
        *,
        timeout_seconds: float = 10.0,
        max_rows: int = 100,
        hidden_columns: frozenset[str] | None = None,
    ) -> None:
        self.engine = engine
        self.timeout_seconds = timeout_seconds
        self.max_rows = max_rows
        self.hidden_columns = hidden_columns or frozenset()

    def execute(self, sql: str) -> ExecutionResult:
        """Run one read-only statement and return at most ``max_rows`` rows.

        Raises:
            ExecutionError: On database errors, timeouts or unsafe sessions.
        """
        backend = self.engine.dialect.name
        started = time.perf_counter()

        try:
            if backend == "sqlite":
                columns, raw_rows, truncated = self._execute_sqlite(sql)
            elif backend in {"postgresql", "postgres"}:
                columns, raw_rows, truncated = self._execute_postgres(sql)
            else:  # pragma: no cover - explicitly unsupported backends
                columns, raw_rows, truncated = self._execute_generic(sql)
        except ExecutionError:
            raise
        except Exception as exc:
            message = str(exc).strip() or exc.__class__.__name__
            raise ExecutionError(message) from exc

        elapsed_ms = (time.perf_counter() - started) * 1000
        truncated = bool(truncated) or len(raw_rows) > self.max_rows
        raw_rows = raw_rows[: self.max_rows]
        visible = [
            (index, name)
            for index, name in enumerate(columns)
            if name.lower() not in self.hidden_columns
        ]
        visible_columns = [name for _, name in visible]
        rows = [[_json_safe(row[index]) for index, _ in visible] for row in raw_rows]
        result = ExecutionResult(
            columns=visible_columns,
            rows=rows,
            row_count=len(rows),
            elapsed_ms=elapsed_ms,
            truncated=truncated,
        )
        logger.info(
            "Query executed in %.1f ms: %d rows, %d columns",
            elapsed_ms,
            result.row_count,
            len(result.columns),
        )
        return result

    # ------------------------------------------------------------------
    # Backend implementations
    # ------------------------------------------------------------------
    def _execute_sqlite(self, sql: str) -> tuple[list[str], list[tuple[Any, ...]], bool]:
        """Execute on SQLite with an interruptible progress handler."""
        deadline = time.monotonic() + self.timeout_seconds
        with self.engine.connect() as connection:
            raw = getattr(connection.connection, "driver_connection", None)
            handler_installed = False
            if isinstance(raw, sqlite3.Connection):
                raw.set_progress_handler(lambda: 1 if time.monotonic() > deadline else 0, 1000)
                handler_installed = True
            try:
                result = connection.execute(text(sql))
                columns = list(result.keys())
                fetched = result.fetchmany(self.max_rows + 1)
            except Exception as exc:
                if time.monotonic() > deadline or "interrupted" in str(exc).lower():
                    raise ExecutionError(
                        f"Query exceeded the {self.timeout_seconds:g}s timeout."
                    ) from exc
                raise
            finally:
                if handler_installed and isinstance(raw, sqlite3.Connection):
                    raw.set_progress_handler(None, 0)
        return columns, fetched, len(fetched) > self.max_rows

    def _execute_postgres(self, sql: str) -> tuple[list[str], list[tuple[Any, ...]], bool]:
        """Execute inside a read-only transaction with a statement timeout."""
        timeout_ms = max(1, int(self.timeout_seconds * 1000))
        with self.engine.connect() as connection:
            transaction = connection.begin()
            try:
                connection.execute(text("SET TRANSACTION READ ONLY"))
                connection.execute(text(f"SET LOCAL statement_timeout = {timeout_ms}"))
                result = connection.execute(text(sql))
                columns = list(result.keys())
                fetched = result.fetchmany(self.max_rows + 1)
                transaction.commit()
            except Exception as exc:
                transaction.rollback()
                if "statement timeout" in str(exc).lower():
                    raise ExecutionError(
                        f"Query exceeded the {self.timeout_seconds:g}s timeout."
                    ) from exc
                raise
        return columns, fetched, len(fetched) > self.max_rows

    def _execute_generic(self, sql: str) -> tuple[list[str], list[tuple[Any, ...]], bool]:
        """Fallback for other SQLAlchemy dialects."""
        with self.engine.connect() as connection:
            result = connection.execute(text(sql))
            columns = list(result.keys())
            fetched = result.fetchmany(self.max_rows + 1)
        return columns, fetched, len(fetched) > self.max_rows


def _json_safe(value: Any) -> Any:
    """Convert database values into JSON-serialisable primitives."""
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else str(value)
    if isinstance(value, Decimal):
        return float(value)
    if isinstance(value, datetime):
        return value.isoformat(sep=" ")
    if isinstance(value, (date, dt_time)):
        return value.isoformat()
    if isinstance(value, (bytes, bytearray, memoryview)):
        return f"<{len(bytes(value))} bytes>"
    return str(value)
