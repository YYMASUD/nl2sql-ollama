"""Application configuration loaded from environment variables or ``.env``.

Nothing in the project hard-codes deployment values: every knob below can be
overridden through the environment, which keeps local, test and Docker runs
consistent.
"""

from __future__ import annotations

import logging
from functools import lru_cache

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

_LOG_LEVELS = {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}


class Settings(BaseSettings):
    """Runtime settings shared by the API, UI, pipeline and evaluation harness."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    db_url: str = "sqlite:///data/chinook.db"
    llm_model: str = "qwen2.5-coder:7b"
    embed_model: str = "nomic-embed-text"
    ollama_host: str = "http://localhost:11434"
    max_rows: int = Field(default=100, ge=1)
    max_retries: int = Field(default=3, ge=1)
    query_timeout_seconds: float = Field(default=10.0, gt=0)
    top_k_tables: int = Field(default=5, ge=1)
    hidden_columns: str = "password,ssn,credit_card"
    sample_rows: int = Field(default=3, ge=0, le=10)
    history_turns: int = Field(default=5, ge=0)
    chroma_dir: str = "data/chroma"
    log_level: str = "INFO"
    sql_dialect: str | None = None
    cors_origins: str = "*"
    full_schema_table_limit: int = Field(default=8, ge=1)
    llm_temperature: float = Field(default=0.0, ge=0, le=2)
    request_timeout_seconds: float = Field(default=120.0, gt=0)
    app_version: str = "1.0.0"

    @field_validator("log_level")
    @classmethod
    def _validate_log_level(cls, value: str) -> str:
        level = value.upper()
        if level not in _LOG_LEVELS:
            raise ValueError(f"log_level must be one of {sorted(_LOG_LEVELS)}")
        return level

    @property
    def hidden_columns_list(self) -> list[str]:
        """Return hidden column names in declaration order, without blanks."""
        return [item.strip() for item in self.hidden_columns.split(",") if item.strip()]

    @property
    def hidden_column_set(self) -> frozenset[str]:
        """Lower-cased set used for case-insensitive column filtering."""
        return frozenset(item.lower() for item in self.hidden_columns_list)

    @property
    def cors_origin_list(self) -> list[str]:
        """Parse the comma-separated CORS origins setting."""
        if self.cors_origins.strip() == "*":
            return ["*"]
        return [item.strip() for item in self.cors_origins.split(",") if item.strip()]


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a process-wide cached :class:`Settings` instance."""
    return Settings()


def configure_logging(level: str | int | None = None) -> None:
    """Configure root logging once, using ``LOG_LEVEL`` by default."""
    resolved = level or get_settings().log_level
    root = logging.getLogger()
    if not root.handlers:
        logging.basicConfig(
            level=resolved,
            format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
            datefmt="%H:%M:%S",
        )
    root.setLevel(resolved)
