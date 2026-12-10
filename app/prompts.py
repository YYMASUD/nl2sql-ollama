"""All prompt templates used by the pipeline.

Keeping prompts in one module makes them easy to review, version and test.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any

SQLITE_FEW_SHOTS: tuple[dict[str, str], ...] = (
    {
        "question": "How many customers are there?",
        "sql": "SELECT COUNT(*) AS customer_count\nFROM Customer;",
    },
    {
        "question": "Top 5 customers by total spending in 2013",
        "sql": (
            "SELECT c.FirstName || ' ' || c.LastName AS customer_name,\n"
            "       ROUND(SUM(il.UnitPrice * il.Quantity), 2) AS total_spent\n"
            "FROM Customer AS c\n"
            "JOIN Invoice AS i ON i.CustomerId = c.CustomerId\n"
            "JOIN InvoiceLine AS il ON il.InvoiceId = i.InvoiceId\n"
            "WHERE strftime('%Y', i.InvoiceDate) = '2013'\n"
            "GROUP BY c.CustomerId, c.FirstName, c.LastName\n"
            "ORDER BY total_spent DESC\n"
            "LIMIT 5;"
        ),
    },
    {
        "question": "Monthly revenue in 2013",
        "sql": (
            "SELECT strftime('%Y-%m', InvoiceDate) AS month,\n"
            "       ROUND(SUM(Total), 2) AS revenue\n"
            "FROM Invoice\n"
            "WHERE strftime('%Y', InvoiceDate) = '2013'\n"
            "GROUP BY month\n"
            "ORDER BY month;"
        ),
    },
    {
        "question": "What is the average employee salary?",
        "sql": "-- CANNOT_ANSWER: the schema has no salary column on Employee.",
    },
)

# The PostgreSQL Chinook dump uses lower-case, snake_case identifiers, so the
# few-shot examples must not suggest the SQLite CamelCase names.
POSTGRES_FEW_SHOTS: tuple[dict[str, str], ...] = (
    {
        "question": "How many customers are there?",
        "sql": "SELECT COUNT(*) AS customer_count\nFROM customer;",
    },
    {
        "question": "Top 5 customers by total spending in 2013",
        "sql": (
            "SELECT c.first_name || ' ' || c.last_name AS customer_name,\n"
            "       ROUND(SUM(il.unit_price * il.quantity), 2) AS total_spent\n"
            "FROM customer AS c\n"
            "JOIN invoice AS i ON i.customer_id = c.customer_id\n"
            "JOIN invoice_line AS il ON il.invoice_id = i.invoice_id\n"
            "WHERE i.invoice_date >= DATE '2013-01-01'\n"
            "  AND i.invoice_date < DATE '2014-01-01'\n"
            "GROUP BY c.customer_id, c.first_name, c.last_name\n"
            "ORDER BY total_spent DESC\n"
            "LIMIT 5;"
        ),
    },
    {
        "question": "Monthly revenue in 2013",
        "sql": (
            "SELECT TO_CHAR(invoice_date, 'YYYY-MM') AS month,\n"
            "       ROUND(SUM(total), 2) AS revenue\n"
            "FROM invoice\n"
            "WHERE invoice_date >= DATE '2013-01-01'\n"
            "  AND invoice_date < DATE '2014-01-01'\n"
            "GROUP BY month\n"
            "ORDER BY month;"
        ),
    },
    {
        "question": "What is the average employee salary?",
        "sql": "-- CANNOT_ANSWER: the schema has no salary column on employee.",
    },
)

# Backwards-compatible alias; the SQLite set remains the canonical example bank.
FEW_SHOT_EXAMPLES = SQLITE_FEW_SHOTS


def few_shots_for(dialect: str) -> tuple[dict[str, str], ...]:
    """Return dialect-appropriate Chinook few-shot examples."""
    if dialect.lower().startswith("postgres"):
        return POSTGRES_FEW_SHOTS
    return SQLITE_FEW_SHOTS


def sql_system_prompt(
    *,
    dialect: str,
    today: str,
    schema_context: str,
    max_rows: int,
    column_notes: str = "",
    include_followup: bool = False,
) -> str:
    """Build the SQL-generation system prompt for the target dialect."""
    followup = ""
    if include_followup:
        followup = (
            "\n### Conversation context\n"
            'The user may refer to earlier turns ("those customers", "the same period"). '
            "Use the previous question/SQL pairs in this conversation to resolve references, "
            "but always return one complete, standalone SQL query.\n"
        )
    notes = column_notes.strip() or (
        "- Use column names exactly as written in the schema; identifiers ending in "
        "_id or Id are keys.\n"
        "- Join only through the foreign keys declared in the schema."
    )

    return f"""You are a senior data analyst and SQL expert.
Translate the user's natural-language question into ONE read-only SQL query.

Database dialect: {dialect}
Today's date: {today}

### Schema
{schema_context}

### Column notes
{notes}
{followup}
### Rules
1. Return exactly one statement that starts with SELECT or WITH.
2. Never use INSERT, UPDATE, DELETE, DROP, ALTER, CREATE, TRUNCATE, GRANT, ATTACH, PRAGMA or any other write/DDL statement.
3. Use only the tables and columns shown in the schema. Never invent table or column names.
4. Join tables explicitly with JOIN ... ON, using the foreign keys shown in the schema.
5. Add LIMIT {max_rows} unless the query is a single-row aggregate. For "top N", use ORDER BY ... DESC LIMIT N.
6. Text matching must be case-insensitive: use LOWER(column) = LOWER('value'), or ILIKE on PostgreSQL.
7. Compute relative dates from today's date ({today}); do not assume another date.
8. Use readable aliases (for example total_revenue, customer_name). Round money and averages to 2 decimals.
9. If the question cannot be answered from this schema, output exactly: -- CANNOT_ANSWER: <short reason>
10. Output exactly one ```sql fenced code block and nothing outside it.
"""


def build_sql_messages(
    question: str,
    *,
    schema_context: str,
    dialect: str,
    today: str,
    max_rows: int,
    column_notes: str = "",
    history: Sequence[dict[str, str]] | None = None,
) -> list[dict[str, str]]:
    """Build system, few-shot, history and user messages for SQL generation."""
    messages: list[dict[str, str]] = [
        {
            "role": "system",
            "content": sql_system_prompt(
                dialect=dialect,
                today=today,
                schema_context=schema_context,
                max_rows=max_rows,
                column_notes=column_notes,
                include_followup=bool(history),
            ),
        }
    ]
    for example in few_shots_for(dialect):
        messages.append({"role": "user", "content": example["question"]})
        messages.append({"role": "assistant", "content": f"```sql\n{example['sql']}\n```"})
    for turn in history or []:
        messages.append({"role": "user", "content": turn["question"]})
        messages.append({"role": "assistant", "content": f"```sql\n{turn['sql']}\n```"})
    messages.append({"role": "user", "content": question})
    return messages


def build_fix_messages(
    question: str,
    *,
    schema_context: str,
    dialect: str,
    today: str,
    max_rows: int,
    previous_sql: str,
    error: str,
    column_notes: str = "",
    history: Sequence[dict[str, str]] | None = None,
) -> list[dict[str, str]]:
    """Build a repair conversation that includes the failing SQL and error."""
    messages = build_sql_messages(
        question,
        schema_context=schema_context,
        dialect=dialect,
        today=today,
        max_rows=max_rows,
        column_notes=column_notes,
        history=history,
    )
    messages.append({"role": "assistant", "content": f"```sql\n{previous_sql.strip()}\n```"})
    messages.append(
        {
            "role": "user",
            "content": (
                "The query above failed. Error:\n"
                f"{error.strip()}\n\n"
                "Fix the query using only the schema tables and columns. "
                "Return exactly one corrected ```sql code block."
            ),
        }
    )
    return messages


def build_summary_messages(
    question: str,
    sql: str,
    columns: Sequence[str],
    rows: Sequence[Sequence[Any]],
    row_count: int,
) -> list[dict[str, str]]:
    """Build a prompt that asks for a short, factual answer summary."""
    preview = [dict(zip(columns, row, strict=False)) for row in rows[:20]]
    payload = json.dumps(
        {
            "question": question,
            "sql": sql,
            "columns": list(columns),
            "rows": preview,
            "row_count": row_count,
        },
        default=str,
    )
    return [
        {
            "role": "system",
            "content": (
                "You are a data analyst explaining query results to a business user. "
                "Answer the question directly in 1-3 sentences. Use ONLY numbers and values "
                "present in the result rows. Never invent values, trends or causes. "
                "If the result is empty, say so clearly. Do not mention SQL unless necessary."
            ),
        },
        {"role": "user", "content": payload},
    ]


def build_chart_messages(
    question: str,
    sql: str,
    columns: Sequence[str],
    rows: Sequence[Sequence[Any]],
) -> list[dict[str, str]]:
    """Build a prompt that returns a chart suggestion as strict JSON."""
    preview = [dict(zip(columns, row, strict=False)) for row in rows[:15]]
    payload = json.dumps(
        {
            "question": question,
            "sql": sql,
            "columns": list(columns),
            "rows": preview,
        },
        default=str,
    )
    return [
        {
            "role": "system",
            "content": (
                "You choose the best chart for a SQL result set. Reply with JSON only, "
                'shaped exactly like {"chart": "bar", "x": "column", "y": "column"}. '
                "Allowed chart values: bar, line, pie, table. "
                "Use line only for time series, pie only for up to 8 category shares, "
                "bar for category comparisons, and table when no chart makes sense. "
                "x and y must be exact column names from the provided columns; use null "
                "for table suggestions. No prose, no markdown fences."
            ),
        },
        {"role": "user", "content": payload},
    ]
