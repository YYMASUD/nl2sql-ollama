"""SQL safety validation built on sqlglot's AST."""

from __future__ import annotations

import logging

import sqlglot
from sqlglot import exp

from app.schema import SchemaInfo

logger = logging.getLogger(__name__)

_FORBIDDEN_NODE_NAMES = (
    "Insert",
    "Update",
    "Delete",
    "Drop",
    "Alter",
    "Create",
    "Command",
    "TruncateTable",
    "Grant",
    "Merge",
    "Copy",
    "Attach",
    "Detach",
    "Pragma",
    "Transaction",
    "Into",
)

_FORBIDDEN_NODES: tuple[type[exp.Expression], ...] = tuple(
    node for name in _FORBIDDEN_NODE_NAMES if (node := getattr(exp, name, None)) is not None
)


class ValidationError(RuntimeError):
    """Raised when generated SQL is unsafe, invalid or references unknown objects."""


class SQLValidator:
    """Validates read-only SQL and enforces the row limit."""

    def __init__(self, schema: SchemaInfo, dialect: str, max_rows: int) -> None:
        self.schema = schema
        self.dialect = dialect
        self.max_rows = max_rows

    def validate(self, sql: str) -> str:
        """Validate ``sql`` and return normalized SQL with a LIMIT applied.

        Args:
            sql: Candidate SQL produced by the language model.

        Raises:
            ValidationError: For empty input, multiple statements, non-read-only
                roots, writes/DDL, or unknown tables.
        """
        sql = (sql or "").strip().rstrip(";").strip()
        if not sql:
            raise ValidationError("The model returned an empty SQL statement.")

        try:
            statements = sqlglot.parse(sql, read=self.dialect)
        except sqlglot.errors.ParseError as exc:
            raise ValidationError(f"SQL could not be parsed: {exc}") from exc

        statements = [statement for statement in statements if statement is not None]
        if len(statements) != 1:
            raise ValidationError(f"Expected exactly one SQL statement, got {len(statements)}.")

        ast = statements[0]
        self._check_root(ast)
        self._check_forbidden_nodes(ast)
        self._check_tables(ast)

        target = ast.this if isinstance(ast, exp.With) else ast
        if not isinstance(target, exp.Select):
            raise ValidationError("Only SELECT queries and WITH ... SELECT queries are allowed.")
        if target.args.get("limit") is None:
            target = target.limit(self.max_rows)

        normalized = target.sql(dialect=self.dialect)
        logger.debug("Validated SQL: %s", normalized)
        return normalized

    def _check_root(self, ast: exp.Expression) -> None:
        """Allow only a SELECT root or a WITH wrapper around a SELECT."""
        if isinstance(ast, exp.Select):
            return
        if isinstance(ast, exp.With) and isinstance(ast.this, exp.Select):
            return
        raise ValidationError(f"Only SELECT/WITH queries are allowed, got {type(ast).__name__}.")

    def _check_forbidden_nodes(self, ast: exp.Expression) -> None:
        """Reject any write, DDL or administrative node anywhere in the tree."""
        for node in ast.walk():
            if isinstance(node, _FORBIDDEN_NODES):
                raise ValidationError(
                    f"Unsafe SQL: {type(node).__name__} statements are not allowed."
                )

    def _check_tables(self, ast: exp.Expression) -> None:
        """Reject references to tables that do not exist in the schema."""
        cte_names = {
            cte.alias_or_name.lower() for cte in ast.find_all(exp.CTE) if cte.alias_or_name
        }
        unknown: list[str] = []
        for table in ast.find_all(exp.Table):
            name = table.name
            if not name or name.lower() in cte_names:
                continue
            if self.schema.find_table(name) is None:
                unknown.append(name)

        if unknown:
            available = ", ".join(self.schema.table_names)
            raise ValidationError(
                f"Unknown table(s): {', '.join(sorted(set(unknown)))}. "
                f"Available tables: {available}."
            )
