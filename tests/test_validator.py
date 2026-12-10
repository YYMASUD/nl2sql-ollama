"""Validator tests: safe statements pass, writes and unknown tables do not."""

from __future__ import annotations

from dataclasses import replace

import pytest

from app.schema import SchemaInfo
from app.validator import SQLValidator, ValidationError


@pytest.fixture()
def validator(schema: SchemaInfo) -> SQLValidator:
    """Validator with a small row limit so LIMIT injection is obvious."""
    return SQLValidator(schema, dialect="sqlite", max_rows=5)


def test_select_is_allowed_and_gets_limit(validator: SQLValidator) -> None:
    sql = validator.validate("SELECT * FROM Customer")
    assert sql.upper().startswith("SELECT")
    assert sql.lower().endswith("limit 5")


def test_existing_limit_is_preserved(validator: SQLValidator) -> None:
    sql = validator.validate("SELECT * FROM Customer LIMIT 2")
    assert "LIMIT 2" in sql.upper()
    assert "LIMIT 5" not in sql.upper()


def test_with_select_is_allowed(validator: SQLValidator) -> None:
    sql = validator.validate(
        "WITH recent AS (SELECT * FROM Invoice WHERE Total > 10) SELECT * FROM recent"
    )
    assert "WITH" in sql.upper()
    assert "limit 5" in sql.lower()


def test_join_is_allowed(validator: SQLValidator) -> None:
    sql = validator.validate(
        "SELECT c.FirstName, SUM(i.Total) FROM Customer c "
        "JOIN Invoice i ON i.CustomerId = c.CustomerId GROUP BY c.CustomerId"
    )
    assert "JOIN" in sql.upper()


@pytest.mark.parametrize(
    "statement",
    [
        "DROP TABLE Customer",
        "DELETE FROM Customer",
        "UPDATE Customer SET Country = 'X'",
        "INSERT INTO Customer (FirstName) VALUES ('x')",
        "CREATE TABLE evil (id INTEGER)",
        "ALTER TABLE Customer ADD COLUMN x TEXT",
        "TRUNCATE TABLE Customer",
        "ATTACH DATABASE 'evil.db' AS evil",
        "PRAGMA table_info(Customer)",
        "GRANT SELECT ON Customer TO evil",
        "VACUUM",
    ],
)
def test_write_statements_are_blocked(validator: SQLValidator, statement: str) -> None:
    with pytest.raises(ValidationError):
        validator.validate(statement)


def test_multiple_statements_are_blocked(validator: SQLValidator) -> None:
    with pytest.raises(ValidationError, match="exactly one"):
        validator.validate("SELECT * FROM Customer; DROP TABLE Customer")


def test_unknown_table_is_blocked(validator: SQLValidator) -> None:
    with pytest.raises(ValidationError, match="Unknown table"):
        validator.validate("SELECT * FROM SecretTable")


def test_unknown_table_in_join_is_blocked(validator: SQLValidator) -> None:
    with pytest.raises(ValidationError, match="Unknown table"):
        validator.validate("SELECT * FROM Customer c JOIN SecretTable s ON s.id = c.CustomerId")


def test_empty_sql_is_blocked(validator: SQLValidator) -> None:
    with pytest.raises(ValidationError):
        validator.validate("   ")


def test_unparseable_sql_is_blocked(validator: SQLValidator) -> None:
    # sqlglot may parse malformed input as a non-SELECT root; either way it must
    # be rejected with a clear validation error.
    with pytest.raises(ValidationError, match="Only SELECT|parsed"):
        validator.validate("SELEC * FORM Customer")


def test_hidden_columns_are_removed_from_schema(schema: SchemaInfo) -> None:
    assert "Password" not in schema.ddl()
    customer = schema.find_table("Customer")
    assert customer is not None
    assert "Password" not in customer.column_names
    assert "FirstName" in customer.column_names


def test_schema_public_has_keys_and_samples(schema: SchemaInfo) -> None:
    payload = schema.public()
    names = {table["name"] for table in payload["tables"]}
    assert {"Customer", "Invoice", "Employee"} <= names
    assert "Password" not in schema.ddl()
    assert "-- sample:" in schema.ddl()


def test_schema_hash_ignores_sample_data(schema: SchemaInfo) -> None:
    customer = schema.tables["Customer"]
    changed = replace(customer, sample_rows=())
    modified = SchemaInfo(dialect=schema.dialect, tables={**schema.tables, "Customer": changed})

    assert modified.hash == schema.hash


def test_column_notes_list_keys(schema: SchemaInfo) -> None:
    notes = schema.column_notes(["Customer", "Invoice"])

    assert "Primary keys:" in notes
    assert "Customer(CustomerId)" in notes
    assert "Invoice.CustomerId -> Customer.CustomerId" in notes
