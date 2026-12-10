"""Shared test fixtures: a small read-only SQLite database and settings."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from app.config import Settings
from app.db import make_engine
from app.schema import SchemaInfo, reflect_schema

SCHEMA_SQL = """
CREATE TABLE Employee (
    EmployeeId INTEGER PRIMARY KEY,
    FirstName TEXT NOT NULL,
    LastName TEXT NOT NULL,
    ReportsTo INTEGER,
    Password TEXT,
    FOREIGN KEY (ReportsTo) REFERENCES Employee (EmployeeId)
);

CREATE TABLE Customer (
    CustomerId INTEGER PRIMARY KEY,
    FirstName TEXT NOT NULL,
    LastName TEXT NOT NULL,
    Country TEXT,
    SupportRepId INTEGER,
    Password TEXT,
    FOREIGN KEY (SupportRepId) REFERENCES Employee (EmployeeId)
);

CREATE TABLE Invoice (
    InvoiceId INTEGER PRIMARY KEY,
    CustomerId INTEGER NOT NULL,
    InvoiceDate TEXT NOT NULL,
    Total REAL NOT NULL,
    FOREIGN KEY (CustomerId) REFERENCES Customer (CustomerId)
);
"""

DATA_SQL = """
INSERT INTO Employee VALUES (1, 'Nancy', 'Edwards', NULL, 'secret');
INSERT INTO Employee VALUES (2, 'Andrew', 'Adams', 1, 'secret');

INSERT INTO Customer VALUES (1, 'Alice', 'Anderson', 'USA', 2, 'hunter2');
INSERT INTO Customer VALUES (2, 'Bob', 'Brown', 'Brazil', 2, 'hunter2');
INSERT INTO Customer VALUES (3, 'Carol', 'Clark', 'USA', 1, 'hunter2');

INSERT INTO Invoice VALUES (1, 1, '2013-01-05', 10.0);
INSERT INTO Invoice VALUES (2, 1, '2013-02-05', 20.0);
INSERT INTO Invoice VALUES (3, 2, '2012-03-01', 5.0);
"""


@pytest.fixture()
def sqlite_db(tmp_path: Path) -> Path:
    """Create a populated SQLite database with three related tables."""
    path = tmp_path / "test.db"
    with sqlite3.connect(path) as connection:
        connection.executescript(SCHEMA_SQL)
        connection.executescript(DATA_SQL)
        connection.commit()
    return path


@pytest.fixture()
def settings(tmp_path: Path, sqlite_db: Path) -> Settings:
    """Settings pointing at the temporary database and a temporary Chroma dir."""
    return Settings(
        db_url=f"sqlite:///{sqlite_db}",
        chroma_dir=str(tmp_path / "chroma"),
        max_rows=100,
        max_retries=3,
        query_timeout_seconds=5,
        top_k_tables=5,
        hidden_columns="password,ssn,credit_card",
        sample_rows=3,
        history_turns=5,
        log_level="WARNING",
    )


@pytest.fixture()
def schema(settings: Settings) -> SchemaInfo:
    """Reflected schema for the temporary database."""
    engine = make_engine(settings.db_url, read_only=True)
    try:
        return reflect_schema(
            engine,
            hidden_columns=settings.hidden_column_set,
            sample_rows=settings.sample_rows,
        )
    finally:
        engine.dispose()
