"""Pydantic request/response models for the HTTP API and UI."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class ChartSuggestion(BaseModel):
    """A suggested visualisation for a result set."""

    model_config = ConfigDict(extra="ignore")

    chart: Literal["bar", "line", "pie", "table"] = "table"
    x: str | None = None
    y: str | None = None


class AskRequest(BaseModel):
    """Body for ``POST /ask``."""

    model_config = ConfigDict(extra="ignore")

    question: str = Field(min_length=1, max_length=4000)
    session_id: str | None = Field(default=None, min_length=1, max_length=128)
    model: str | None = Field(default=None, min_length=1, max_length=128)


class AskResponse(BaseModel):
    """Full pipeline result for one question."""

    model_config = ConfigDict(extra="ignore")

    question: str
    session_id: str
    answerable: bool = True
    sql: str | None = None
    columns: list[str] = Field(default_factory=list)
    rows: list[list[Any]] = Field(default_factory=list)
    row_count: int = 0
    summary: str = ""
    chart: ChartSuggestion = Field(default_factory=ChartSuggestion)
    attempts: int = 0
    timings: dict[str, float] = Field(default_factory=dict)
    tables_used: list[str] = Field(default_factory=list)
    error: str | None = None


class HistoryTurn(BaseModel):
    """One past question/SQL pair."""

    question: str
    sql: str
    timestamp: str


class HistoryResponse(BaseModel):
    """Response for ``GET /history``."""

    session_id: str
    turns: list[HistoryTurn] = Field(default_factory=list)


class HealthResponse(BaseModel):
    """Response for ``GET /health``."""

    status: Literal["ok", "degraded"]
    database: bool
    ollama: bool
    model: str
    dialect: str | None = None
    tables: int = 0
    version: str


class SchemaResponse(BaseModel):
    """Response for ``GET /schema``."""

    dialect: str
    tables: list[dict[str, Any]]


class ErrorResponse(BaseModel):
    """Standard error body."""

    detail: str
