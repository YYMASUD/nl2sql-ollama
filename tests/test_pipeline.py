"""Pipeline tests with a fully mocked LLM (no Ollama required)."""

from __future__ import annotations

from collections.abc import Sequence

import pytest

from app.config import Settings
from app.db import make_engine
from app.executor import ExecutionError, QueryExecutor
from app.llm import LLMError
from app.pipeline import NL2SQLPipeline


class FakeLLM:
    """Deterministic stand-in for :class:`app.llm.OllamaClient`."""

    def __init__(
        self,
        sql_responses: Sequence[str],
        *,
        summary: str = "There are 3 customers.",
        chart: str = '{"chart": "bar", "x": "n", "y": "n"}',
    ) -> None:
        self.sql_responses = list(sql_responses)
        self.summary = summary
        self.chart = chart
        self.calls: list[list[dict[str, str]]] = []

    def chat(
        self,
        messages: Sequence[dict[str, str]],
        *,
        model: str | None = None,
        temperature: float | None = None,
        format: str | None = None,
    ) -> str:
        self.calls.append(list(messages))
        system = messages[0]["content"].lower()
        if "choose the best chart" in system:
            return self.chart
        if "explaining query results" in system:
            return self.summary
        if not self.sql_responses:
            raise AssertionError("No more fake SQL responses queued")
        return self.sql_responses.pop(0)

    def embed(self, texts: Sequence[str], *, model: str | None = None) -> list[list[float]]:
        raise LLMError("embeddings disabled in tests")

    def list_models(self) -> list[str]:
        return ["fake-model"]

    def is_available(self) -> bool:
        return True


@pytest.fixture()
def make_pipeline(settings: Settings):
    """Factory that wires a fake LLM into a real pipeline."""

    def _factory(llm: FakeLLM) -> NL2SQLPipeline:
        return NL2SQLPipeline(settings=settings, llm=llm)

    return _factory


def test_retry_after_invalid_sql(make_pipeline, settings: Settings) -> None:
    llm = FakeLLM(
        [
            "```sql\nDELETE FROM Customer\n```",
            "```sql\nSELECT COUNT(*) AS n FROM Customer\n```",
        ]
    )
    pipeline = make_pipeline(llm)

    response = pipeline.ask("How many customers are there?")

    assert response["attempts"] == 2
    assert response["error"] is None
    assert response["rows"] == [[3]]
    assert response["columns"] == ["n"]
    assert "COUNT" in (response["sql"] or "").upper()
    # The second LLM call must contain the validation error for the model.
    fix_messages = llm.calls[1]
    assert "only select/with" in fix_messages[-1]["content"].lower()


def test_retry_after_execution_error(make_pipeline) -> None:
    llm = FakeLLM(
        [
            "```sql\nSELECT MissingColumn FROM Customer\n```",
            "```sql\nSELECT FirstName FROM Customer\n```",
        ]
    )
    pipeline = make_pipeline(llm)

    response = pipeline.ask("Give me the customer names")

    assert response["attempts"] == 2
    assert response["rows"] == [["Alice"], ["Bob"], ["Carol"]]


def test_failure_after_max_retries(make_pipeline) -> None:
    llm = FakeLLM(["```sql\nSELECT * FROM Nope\n```"] * 3)
    pipeline = make_pipeline(llm)

    response = pipeline.ask("Anything")

    assert response["attempts"] == 3
    assert response["error"] is not None
    assert response["rows"] == []
    assert "could not produce a working query" in response["summary"].lower()


def test_cannot_answer_is_clean(make_pipeline) -> None:
    llm = FakeLLM(["-- CANNOT_ANSWER: the schema has no salary column."])
    pipeline = make_pipeline(llm)

    response = pipeline.ask("What is the average salary?")

    assert response["answerable"] is False
    assert response["sql"] is None
    assert response["error"] is None
    assert "salary" in response["summary"]
    assert response["attempts"] == 1


def test_chart_json_fallback_to_table(make_pipeline) -> None:
    llm = FakeLLM(["```sql\nSELECT COUNT(*) AS n FROM Customer\n```"], chart="not json at all")
    pipeline = make_pipeline(llm)

    response = pipeline.ask("How many customers?")

    assert response["chart"]["chart"] == "table"
    assert response["chart"]["x"] is None


def test_hidden_columns_are_not_returned(make_pipeline) -> None:
    llm = FakeLLM(["```sql\nSELECT Password, FirstName FROM Customer\n```"])
    pipeline = make_pipeline(llm)

    response = pipeline.ask("Show names")

    assert response["columns"] == ["FirstName"]
    assert response["rows"] == [["Alice"], ["Bob"], ["Carol"]]


def test_history_is_used_and_stored(make_pipeline) -> None:
    llm = FakeLLM(
        [
            "```sql\nSELECT COUNT(*) AS n FROM Customer\n```",
            "```sql\nSELECT COUNT(*) AS n FROM Invoice\n```",
        ]
    )
    pipeline = make_pipeline(llm)

    first = pipeline.ask("How many customers?", session_id="s1")
    second = pipeline.ask("And how many invoices?", session_id="s1")

    assert first["session_id"] == "s1"
    assert second["attempts"] == 1
    history = pipeline.memory.history("s1")
    assert [turn["question"] for turn in history] == [
        "How many customers?",
        "And how many invoices?",
    ]
    # Follow-up prompt must include earlier turns.
    flattened = " ".join(message["content"] for message in llm.calls[1])
    assert "How many customers?" in flattened


def test_health_reports_database(make_pipeline) -> None:
    llm = FakeLLM(["```sql\nSELECT 1\n```"])
    pipeline = make_pipeline(llm)

    health = pipeline.health()

    assert health["database"] is True
    assert health["status"] == "ok"
    assert health["tables"] == 3


def test_health_is_degraded_without_ollama(make_pipeline) -> None:
    llm = FakeLLM(["```sql\nSELECT 1\n```"])
    llm.is_available = lambda: False  # type: ignore[method-assign]
    pipeline = make_pipeline(llm)

    health = pipeline.health()

    assert health["database"] is True
    assert health["ollama"] is False
    assert health["status"] == "degraded"


def test_prompt_contains_schema_and_column_notes(make_pipeline) -> None:
    llm = FakeLLM(["```sql\nSELECT COUNT(*) AS n FROM Customer\n```"])
    pipeline = make_pipeline(llm)

    pipeline.ask("How many customers?")

    system_prompt = llm.calls[0][0]["content"]
    assert "### Column notes" in system_prompt
    assert "Primary keys:" in system_prompt
    assert "Customer.SupportRepId -> Employee.EmployeeId" in system_prompt
    assert "Invoice.CustomerId -> Customer.CustomerId" in system_prompt


def test_executor_caps_rows_and_marks_truncated(settings: Settings) -> None:
    engine = make_engine(settings.db_url, read_only=True)
    try:
        result = QueryExecutor(engine, max_rows=2).execute(
            "SELECT CustomerId FROM Customer ORDER BY CustomerId"
        )
    finally:
        engine.dispose()

    assert result.row_count == 2
    assert len(result.rows) == 2
    assert result.rows == [[1], [2]]
    assert result.truncated is True


def test_executor_enforces_timeout(settings: Settings) -> None:
    engine = make_engine(settings.db_url, read_only=True)
    sql = (
        "WITH RECURSIVE cnt(x) AS ("
        "SELECT 1 UNION ALL SELECT x + 1 FROM cnt WHERE x < 100000000"
        ") SELECT COUNT(*) FROM cnt"
    )
    try:
        with pytest.raises(ExecutionError, match="timeout"):
            QueryExecutor(engine, timeout_seconds=0.05).execute(sql)
    finally:
        engine.dispose()
