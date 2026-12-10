"""End-to-end orchestration: retrieve, generate, validate, execute, retry, explain."""

from __future__ import annotations

import logging
import re
import time
import uuid
from collections.abc import Sequence
from datetime import date
from typing import Any

from sqlalchemy import Engine

from app.config import Settings, configure_logging, get_settings
from app.db import check_connection, make_engine, sqlglot_dialect
from app.executor import ExecutionError, ExecutionResult, QueryExecutor
from app.llm import LLMError, OllamaClient, extract_json_object, extract_sql
from app.memory import ConversationMemory
from app.models import ChartSuggestion
from app.prompts import (
    build_chart_messages,
    build_fix_messages,
    build_sql_messages,
    build_summary_messages,
)
from app.retriever import SchemaRetriever
from app.schema import SchemaInfo, reflect_schema
from app.validator import SQLValidator, ValidationError

logger = logging.getLogger(__name__)

_CANNOT_ANSWER_RE = re.compile(r"CANNOT_ANSWER\s*[:\-]\s*(.+)", re.IGNORECASE)


def parse_cannot_answer(text: str) -> str | None:
    """Return the reason from a ``-- CANNOT_ANSWER: ...`` marker, if present."""
    match = _CANNOT_ANSWER_RE.search(text or "")
    if not match:
        return None
    reason = match.group(1).strip().strip("-").strip()
    return reason or "The question cannot be answered from the available schema."


class NL2SQLPipeline:
    """Coordinates every stage of the natural-language-to-SQL flow."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        engine: Engine | None = None,
        llm: OllamaClient | None = None,
        retriever: SchemaRetriever | None = None,
        memory: ConversationMemory | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        configure_logging(self.settings.log_level)

        self.engine = engine or make_engine(
            self.settings.db_url,
            read_only=True,
            timeout_seconds=self.settings.query_timeout_seconds,
        )
        self.schema: SchemaInfo = reflect_schema(
            self.engine,
            hidden_columns=self.settings.hidden_column_set,
            sample_rows=self.settings.sample_rows,
        )
        self.dialect = sqlglot_dialect(self.engine, self.settings.sql_dialect)
        self.validator = SQLValidator(self.schema, self.dialect, self.settings.max_rows)
        self.executor = QueryExecutor(
            self.engine,
            timeout_seconds=self.settings.query_timeout_seconds,
            max_rows=self.settings.max_rows,
            hidden_columns=self.settings.hidden_column_set,
        )
        self.llm = llm or OllamaClient(self.settings)
        self.retriever = retriever or SchemaRetriever(self.schema, self.llm, self.settings)
        self.memory = memory or ConversationMemory(self.settings.history_turns)

        warm_up = getattr(self.retriever, "warm_up", None)
        if callable(warm_up):
            warm_up()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def ask(
        self,
        question: str,
        session_id: str | None = None,
        model: str | None = None,
    ) -> dict[str, Any]:
        """Answer one question and return a serialisable pipeline result."""
        question = (question or "").strip()
        if not question:
            raise ValueError("Question must not be empty.")

        session_id = session_id or uuid.uuid4().hex
        history = self.memory.history(session_id)
        timings: dict[str, float] = {
            "retrieval_ms": 0.0,
            "generation_ms": 0.0,
            "validation_ms": 0.0,
            "execution_ms": 0.0,
            "summary_ms": 0.0,
            "chart_ms": 0.0,
        }
        started = time.perf_counter()
        today = date.today().isoformat()

        # 1. Schema retrieval -------------------------------------------------
        stage = time.perf_counter()
        tables = self.retriever.tables_for(question)
        schema_context = self.retriever.context_for(question, tables)
        column_notes = self.schema.column_notes(tables)
        timings["retrieval_ms"] = _elapsed_ms(stage)
        logger.info("Question: %s (tables: %s)", question, ", ".join(tables))

        # 2. Generate / validate / execute with retries ----------------------
        sql: str | None = None
        last_error: str | None = None
        result: ExecutionResult | None = None
        attempts = 0
        messages = build_sql_messages(
            question,
            schema_context=schema_context,
            dialect=self.dialect,
            today=today,
            max_rows=self.settings.max_rows,
            column_notes=column_notes,
            history=history,
        )

        for attempt in range(1, self.settings.max_retries + 1):
            attempts = attempt
            stage = time.perf_counter()
            try:
                if attempt == 1:
                    raw = self.llm.chat(messages, model=model)
                else:
                    fix_messages = build_fix_messages(
                        question,
                        schema_context=schema_context,
                        dialect=self.dialect,
                        today=today,
                        max_rows=self.settings.max_rows,
                        previous_sql=sql or "",
                        error=last_error or "Unknown error",
                        column_notes=column_notes,
                        history=history,
                    )
                    raw = self.llm.chat(fix_messages, model=model)
            except LLMError as exc:
                timings["generation_ms"] += _elapsed_ms(stage)
                logger.error("Generation failed: %s", exc)
                last_error = str(exc)
                break
            timings["generation_ms"] += _elapsed_ms(stage)

            reason = parse_cannot_answer(raw)
            if reason:
                logger.info("Model reported CANNOT_ANSWER: %s", reason)
                return self._cannot_answer(
                    question=question,
                    session_id=session_id,
                    reason=reason,
                    attempts=attempts,
                    timings=timings,
                    tables=tables,
                    started=started,
                )

            sql = extract_sql(raw)
            stage = time.perf_counter()
            try:
                validated = self.validator.validate(sql)
            except ValidationError as exc:
                timings["validation_ms"] += _elapsed_ms(stage)
                last_error = str(exc)
                logger.warning("Validation failed (attempt %d): %s", attempt, exc)
                continue
            timings["validation_ms"] += _elapsed_ms(stage)

            stage = time.perf_counter()
            try:
                result = self.executor.execute(validated)
            except ExecutionError as exc:
                timings["execution_ms"] += _elapsed_ms(stage)
                last_error = str(exc)
                logger.warning("Execution failed (attempt %d): %s", attempt, exc)
                continue
            timings["execution_ms"] += _elapsed_ms(stage)
            sql = validated
            break

        if result is None:
            return self._failure(
                question=question,
                session_id=session_id,
                sql=sql,
                error=last_error or "The query could not be generated.",
                attempts=attempts,
                timings=timings,
                tables=tables,
                started=started,
            )

        # 3. Summary ---------------------------------------------------------
        stage = time.perf_counter()
        summary = self._summarize(question, sql, result, model=model)
        timings["summary_ms"] = _elapsed_ms(stage)

        # 4. Chart suggestion ------------------------------------------------
        stage = time.perf_counter()
        chart = self._suggest_chart(question, sql, result, model=model)
        timings["chart_ms"] = _elapsed_ms(stage)

        self.memory.add_turn(session_id, question, sql)
        timings["total_ms"] = _elapsed_ms(started)
        logger.info("Answered in %.0f ms after %d attempt(s)", timings["total_ms"], attempts)

        return {
            "question": question,
            "session_id": session_id,
            "answerable": True,
            "sql": sql,
            "columns": result.columns,
            "rows": result.rows,
            "row_count": result.row_count,
            "summary": summary,
            "chart": chart.model_dump(),
            "attempts": attempts,
            "timings": _rounded(timings),
            "tables_used": tables,
            "error": None,
        }

    def health(self) -> dict[str, Any]:
        """Check database and Ollama connectivity."""
        database_ok = check_connection(self.engine)
        ollama_ok = self.llm.is_available()
        return {
            "status": "ok" if database_ok and ollama_ok else "degraded",
            "database": database_ok,
            "ollama": ollama_ok,
            "model": self.settings.llm_model,
            "dialect": self.dialect,
            "tables": len(self.schema.tables),
            "version": self.settings.app_version,
        }

    def refresh_schema(self) -> SchemaInfo:
        """Re-reflect the schema (useful after a database reload)."""
        self.schema = reflect_schema(
            self.engine,
            hidden_columns=self.settings.hidden_column_set,
            sample_rows=self.settings.sample_rows,
        )
        self.validator = SQLValidator(self.schema, self.dialect, self.settings.max_rows)
        self.retriever = SchemaRetriever(self.schema, self.llm, self.settings)
        return self.schema

    # ------------------------------------------------------------------
    # Stage helpers
    # ------------------------------------------------------------------
    def _summarize(
        self,
        question: str,
        sql: str,
        result: ExecutionResult,
        *,
        model: str | None = None,
    ) -> str:
        """Ask the model for a short factual summary; fall back deterministically."""
        messages = build_summary_messages(
            question, sql, result.columns, result.rows, result.row_count
        )
        try:
            return self.llm.chat(messages, model=model).strip()
        except LLMError as exc:
            logger.warning("Summary generation failed: %s", exc)
            if result.row_count == 0:
                return "The query returned no rows."
            return f"The query returned {result.row_count} row(s)."

    def _suggest_chart(
        self,
        question: str,
        sql: str,
        result: ExecutionResult,
        *,
        model: str | None = None,
    ) -> ChartSuggestion:
        """Ask the model for a chart suggestion and validate it fallback-safely."""
        messages = build_chart_messages(question, sql, result.columns, result.rows)
        try:
            raw = self.llm.chat(messages, model=model, format="json")
        except LLMError as exc:
            logger.warning("Chart suggestion failed: %s", exc)
            return ChartSuggestion(chart="table")

        payload = extract_json_object(raw)
        if not payload:
            logger.warning("Chart response was not valid JSON; using table")
            return ChartSuggestion(chart="table")

        chart_type = str(payload.get("chart") or "table").lower()
        if chart_type not in {"bar", "line", "pie", "table"}:
            chart_type = "table"
        x = payload.get("x") if isinstance(payload.get("x"), str) else None
        y = payload.get("y") if isinstance(payload.get("y"), str) else None

        if chart_type in {"bar", "line", "pie"}:
            if x not in result.columns or y not in result.columns:
                logger.warning("Chart columns %r/%r not in result; using table", x, y)
                return ChartSuggestion(chart="table")
        else:
            x = y = None

        return ChartSuggestion(chart=chart_type, x=x, y=y)

    def _cannot_answer(
        self,
        *,
        question: str,
        session_id: str,
        reason: str,
        attempts: int,
        timings: dict[str, float],
        tables: Sequence[str],
        started: float,
    ) -> dict[str, Any]:
        """Build a clean, non-error response for an unanswerable question."""
        timings["total_ms"] = _elapsed_ms(started)
        return {
            "question": question,
            "session_id": session_id,
            "answerable": False,
            "sql": None,
            "columns": [],
            "rows": [],
            "row_count": 0,
            "summary": reason,
            "chart": ChartSuggestion(chart="table").model_dump(),
            "attempts": attempts,
            "timings": _rounded(timings),
            "tables_used": list(tables),
            "error": None,
        }

    def _failure(
        self,
        *,
        question: str,
        session_id: str,
        sql: str | None,
        error: str,
        attempts: int,
        timings: dict[str, float],
        tables: Sequence[str],
        started: float,
    ) -> dict[str, Any]:
        """Build a friendly response when every attempt failed."""
        timings["total_ms"] = _elapsed_ms(started)
        return {
            "question": question,
            "session_id": session_id,
            "answerable": True,
            "sql": sql,
            "columns": [],
            "rows": [],
            "row_count": 0,
            "summary": (
                "I could not produce a working query after "
                f"{attempts} attempt(s). Try rephrasing the question."
            ),
            "chart": ChartSuggestion(chart="table").model_dump(),
            "attempts": attempts,
            "timings": _rounded(timings),
            "tables_used": list(tables),
            "error": error,
        }


def _elapsed_ms(start: float) -> float:
    """Milliseconds since ``start`` (a ``time.perf_counter`` value)."""
    return (time.perf_counter() - start) * 1000


def _rounded(timings: dict[str, float]) -> dict[str, float]:
    """Round every timing to two decimals for transport."""
    return {key: round(value, 2) for key, value in timings.items()}
