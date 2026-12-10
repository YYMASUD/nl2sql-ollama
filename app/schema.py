"""Database schema reflection and compact DDL rendering."""

from __future__ import annotations

import hashlib
import logging
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

from sqlalchemy import Engine, inspect, text

logger = logging.getLogger(__name__)

_MAX_SAMPLE_VALUE = 50


@dataclass(frozen=True, slots=True)
class ColumnInfo:
    """A single column in a reflected table."""

    name: str
    type: str
    nullable: bool
    primary_key: bool
    default: str | None = None


@dataclass(frozen=True, slots=True)
class ForeignKeyInfo:
    """A single-column foreign key relationship."""

    column: str
    referred_table: str
    referred_column: str


@dataclass(frozen=True, slots=True)
class TableInfo:
    """A reflected table with columns, keys and up to N sample rows."""

    name: str
    columns: tuple[ColumnInfo, ...]
    foreign_keys: tuple[ForeignKeyInfo, ...] = ()
    sample_rows: tuple[dict[str, str], ...] = ()

    @property
    def column_names(self) -> list[str]:
        """Column names in declaration order."""
        return [column.name for column in self.columns]


@dataclass(frozen=True, slots=True)
class SchemaInfo:
    """The complete reflected schema for one database."""

    dialect: str
    tables: Mapping[str, TableInfo]

    @property
    def table_names(self) -> list[str]:
        """Sorted table names."""
        return sorted(self.tables)

    def find_table(self, name: str) -> TableInfo | None:
        """Look up a table case-insensitively."""
        if name in self.tables:
            return self.tables[name]
        lowered = name.lower()
        for table_name, table in self.tables.items():
            if table_name.lower() == lowered:
                return table
        return None

    def has_table(self, name: str) -> bool:
        """Case-insensitive table existence check."""
        return self.find_table(name) is not None

    def table_ddl(self, table: TableInfo | str) -> str:
        """Render one table as a compact ``CREATE TABLE`` statement."""
        info = self.find_table(table) if isinstance(table, str) else table
        if info is None:
            raise KeyError(f"Unknown table: {table}")

        primary_keys = [column.name for column in info.columns if column.primary_key]
        lines: list[str] = []
        for column in info.columns:
            parts = [column.name, column.type or "TEXT"]
            if not column.nullable:
                parts.append("NOT NULL")
            if column.default is not None and column.default != "":
                parts.append(f"DEFAULT {column.default}")
            lines.append("  " + " ".join(parts))
        if primary_keys:
            lines.append(f"  PRIMARY KEY ({', '.join(primary_keys)})")
        for fk in info.foreign_keys:
            lines.append(
                f"  FOREIGN KEY ({fk.column}) REFERENCES {fk.referred_table} "
                f"({fk.referred_column})"
            )
        return f"CREATE TABLE {info.name} (\n" + ",\n".join(lines) + "\n);"

    def ddl(self, table_names: Iterable[str] | None = None) -> str:
        """Render the full schema (or a subset) as DDL plus sample comments."""
        names = list(table_names) if table_names is not None else self.table_names
        blocks: list[str] = []
        for name in names:
            table = self.find_table(name)
            if table is None:
                continue
            block = self.table_ddl(table)
            if table.sample_rows:
                samples = "\n".join(
                    "-- sample: " + ", ".join(f"{k}={v}" for k, v in row.items())
                    for row in table.sample_rows
                )
                block = f"{block}\n{samples}"
            blocks.append(block)
        return "\n\n".join(blocks)

    def describe_table(self, table: TableInfo | str) -> str:
        """One-line description used for embedding-based table retrieval."""
        info = self.find_table(table) if isinstance(table, str) else table
        if info is None:
            raise KeyError(f"Unknown table: {table}")
        columns = ", ".join(f"{column.name} {column.type}" for column in info.columns)
        description = f"Table {info.name}: {columns}."
        if info.foreign_keys:
            links = "; ".join(
                f"{fk.column} -> {fk.referred_table}.{fk.referred_column}"
                for fk in info.foreign_keys
            )
            description += f" Foreign keys: {links}."
        return description

    @property
    def hash(self) -> str:
        """Stable hash of the schema structure, used to invalidate the index.

        Sample row values deliberately do not participate: data changes should
        not force a ChromaDB rebuild.
        """
        payload = "\n".join(
            [self.dialect, *(self.table_ddl(self.tables[name]) for name in self.table_names)]
        )
        return hashlib.sha256(payload.encode()).hexdigest()

    def column_notes(self, table_names: Iterable[str] | None = None, max_items: int = 40) -> str:
        """Summarise primary and foreign keys for prompt ``Column notes``."""
        names = list(table_names) if table_names is not None else self.table_names
        primary_keys: list[str] = []
        foreign_keys: list[str] = []
        for name in names:
            table = self.find_table(name)
            if table is None:
                continue
            pk_columns = [column.name for column in table.columns if column.primary_key]
            if pk_columns:
                primary_keys.append(f"{table.name}({', '.join(pk_columns)})")
            foreign_keys.extend(
                f"{table.name}.{fk.column} -> {fk.referred_table}.{fk.referred_column}"
                for fk in table.foreign_keys
            )

        lines: list[str] = []
        if primary_keys:
            lines.append("Primary keys: " + "; ".join(primary_keys))
        if foreign_keys:
            shown = foreign_keys[:max_items]
            suffix = (
                f"; ... (+{len(foreign_keys) - len(shown)} more)"
                if len(foreign_keys) > len(shown)
                else ""
            )
            lines.append("Foreign keys: " + "; ".join(shown) + suffix)
        return "\n".join(lines)

    def public(self) -> dict[str, Any]:
        """JSON-safe schema representation (hidden columns already removed)."""
        return {
            "dialect": self.dialect,
            "tables": [
                {
                    "name": table.name,
                    "columns": [
                        {
                            "name": column.name,
                            "type": column.type,
                            "nullable": column.nullable,
                            "primary_key": column.primary_key,
                        }
                        for column in table.columns
                    ],
                    "foreign_keys": [
                        {
                            "column": fk.column,
                            "referred_table": fk.referred_table,
                            "referred_column": fk.referred_column,
                        }
                        for fk in table.foreign_keys
                    ],
                }
                for table in (self.tables[name] for name in self.table_names)
            ],
        }


def _format_value(value: Any, max_length: int = _MAX_SAMPLE_VALUE) -> str:
    """Render a sample cell as a compact, truncated string."""
    if value is None:
        return "NULL"
    if isinstance(value, (bytes, bytearray, memoryview)):
        text_value = f"<{len(bytes(value))} bytes>"
    else:
        text_value = str(value)
    text_value = " ".join(text_value.split())
    if len(text_value) > max_length:
        text_value = text_value[: max_length - 3] + "..."
    return text_value


def _fetch_samples(
    engine: Engine, table_name: str, limit: int, hidden: frozenset[str]
) -> tuple[dict[str, str], ...]:
    """Fetch up to ``limit`` sample rows as flattened strings."""
    if limit <= 0:
        return ()
    preparer = engine.dialect.identifier_preparer
    quoted = preparer.quote(table_name)
    try:
        with engine.connect() as connection:
            rows = connection.execute(text(f"SELECT * FROM {quoted} LIMIT {int(limit)}")).mappings()
            samples = []
            for row in rows:
                samples.append(
                    {
                        str(key): _format_value(value)
                        for key, value in row.items()
                        if str(key).lower() not in hidden
                    }
                )
            return tuple(samples)
    except Exception:  # pragma: no cover - vendor-specific quoting issues
        logger.warning("Could not read sample rows for table %s", table_name, exc_info=True)
        return ()


def reflect_schema(
    engine: Engine,
    *,
    hidden_columns: frozenset[str] | None = None,
    sample_rows: int = 3,
) -> SchemaInfo:
    """Reflect tables, columns, keys and sample rows from a database.

    Args:
        engine: Connected SQLAlchemy engine.
        hidden_columns: Lower-cased column names to remove everywhere.
        sample_rows: Number of sample rows to include per table (0 disables).
    """
    hidden = hidden_columns or frozenset()
    inspector = inspect(engine)
    tables: dict[str, TableInfo] = {}

    for table_name in sorted(inspector.get_table_names()):
        raw_columns = inspector.get_columns(table_name)
        pk_info = inspector.get_pk_constraint(table_name)
        primary_keys = set(pk_info.get("constrained_columns") or [])

        columns: list[ColumnInfo] = []
        for column in raw_columns:
            name = str(column["name"])
            if name.lower() in hidden:
                continue
            columns.append(
                ColumnInfo(
                    name=name,
                    type=str(column.get("type") or "TEXT").upper(),
                    nullable=bool(column.get("nullable", True)),
                    primary_key=name in primary_keys,
                    default=(None if column.get("default") is None else str(column.get("default"))),
                )
            )

        foreign_keys: list[ForeignKeyInfo] = []
        for fk in inspector.get_foreign_keys(table_name):
            constrained = fk.get("constrained_columns") or []
            referred = fk.get("referred_columns") or []
            referred_table = str(fk.get("referred_table") or "")
            for local_column, remote_column in zip(constrained, referred, strict=False):
                if str(local_column).lower() in hidden or str(remote_column).lower() in hidden:
                    continue
                foreign_keys.append(
                    ForeignKeyInfo(
                        column=str(local_column),
                        referred_table=referred_table,
                        referred_column=str(remote_column),
                    )
                )

        tables[table_name] = TableInfo(
            name=table_name,
            columns=tuple(columns),
            foreign_keys=tuple(foreign_keys),
            sample_rows=_fetch_samples(engine, table_name, sample_rows, hidden),
        )

    schema = SchemaInfo(dialect=engine.dialect.name, tables=tables)
    logger.info("Reflected %d tables (%s)", len(tables), schema.dialect)
    return schema
