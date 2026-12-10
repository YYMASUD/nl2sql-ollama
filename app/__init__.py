"""nl2sql-ollama: a fully local natural-language-to-SQL assistant."""

from app.config import Settings, get_settings
from app.pipeline import NL2SQLPipeline

__all__ = ["NL2SQLPipeline", "Settings", "get_settings"]
