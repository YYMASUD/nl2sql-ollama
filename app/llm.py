"""Thin, typed wrapper around the Ollama Python client."""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Iterable, Sequence
from typing import Any

import ollama

from app.config import Settings, get_settings

logger = logging.getLogger(__name__)


class LLMError(RuntimeError):
    """Raised when Ollama is unreachable or returns an unusable response."""


class OllamaClient:
    """Synchronous Ollama client for chat, embeddings and model listing."""

    def __init__(self, settings: Settings | None = None, client: Any | None = None) -> None:
        self.settings = settings or get_settings()
        self._client = client or ollama.Client(
            host=self.settings.ollama_host,
            timeout=self.settings.request_timeout_seconds,
        )

    def chat(
        self,
        messages: Sequence[dict[str, str]],
        *,
        model: str | None = None,
        temperature: float | None = None,
        format: str | None = None,
    ) -> str:
        """Send a chat request and return the assistant message content.

        Args:
            messages: Chat messages in Ollama/OpenAI format.
            model: Override the configured model.
            temperature: Override the configured temperature (default 0).
            format: Optional Ollama response format (``"json"``).

        Raises:
            LLMError: If Ollama fails or returns an empty message.
        """
        resolved_model = model or self.settings.llm_model
        resolved_temperature = self.settings.llm_temperature if temperature is None else temperature
        try:
            response = self._client.chat(
                model=resolved_model,
                messages=list(messages),
                format=format,
                options={"temperature": resolved_temperature},
            )
        except Exception as exc:  # pragma: no cover - network dependent
            raise LLMError(f"Ollama chat failed for model '{resolved_model}': {exc}") from exc

        content = _message_content(response)
        if not content or not content.strip():
            raise LLMError(f"Model '{resolved_model}' returned an empty response")
        logger.debug("LLM response (%d chars)", len(content))
        return content.strip()

    def embed(self, texts: Iterable[str], *, model: str | None = None) -> list[list[float]]:
        """Embed texts with the configured embedding model."""
        resolved_model = model or self.settings.embed_model
        payload = list(texts)
        try:
            response = self._client.embed(model=resolved_model, input=payload)
        except Exception as exc:  # pragma: no cover - network dependent
            raise LLMError(f"Ollama embedding failed for model '{resolved_model}': {exc}") from exc

        embeddings = _response_field(response, "embeddings")
        if not embeddings or len(embeddings) != len(payload):
            raise LLMError(
                f"Model '{resolved_model}' returned {len(embeddings or [])} "
                f"embeddings for {len(payload)} inputs"
            )
        return [list(map(float, vector)) for vector in embeddings]

    def list_models(self) -> list[str]:
        """Return locally available model names."""
        try:
            response = self._client.list()
        except Exception as exc:  # pragma: no cover - network dependent
            raise LLMError(f"Could not list Ollama models: {exc}") from exc

        models = _response_field(response, "models") or []
        names: list[str] = []
        for model in models:
            name = _response_field(model, "model") or _response_field(model, "name")
            if name:
                names.append(str(name))
        return names

    def is_available(self) -> bool:
        """Best-effort connectivity probe used by ``/health``."""
        try:
            self.list_models()
            return True
        except LLMError:
            return False


def _message_content(response: Any) -> str:
    """Read ``response.message.content`` across dict/object response shapes."""
    message = _response_field(response, "message")
    if message is None:
        return ""
    content = _response_field(message, "content")
    return str(content or "")


def _response_field(obj: Any, field: str) -> Any:
    """Fetch a field from either a mapping or an attribute-style object."""
    if isinstance(obj, dict):
        return obj.get(field)
    return getattr(obj, field, None)


def extract_sql(text: str) -> str:
    """Extract a SQL statement from a fenced block or raw model output."""
    if not text:
        return ""
    fenced = re.search(r"```(?:sql)?\s*(.*?)```", text, re.IGNORECASE | re.DOTALL)
    candidate = fenced.group(1) if fenced else text
    candidate = candidate.strip()

    if not fenced:
        lines = candidate.splitlines()
        for index, line in enumerate(lines):
            stripped = line.strip()
            upper = stripped.upper()
            if upper.startswith("SELECT") or upper.startswith("WITH") or upper.startswith("--"):
                candidate = "\n".join(lines[index:])
                break
    return candidate.strip().rstrip(";").strip()


def extract_json_object(text: str) -> dict[str, Any] | None:
    """Extract and parse the first JSON object found in a model response."""
    if not text:
        return None
    candidates: list[str] = []
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.IGNORECASE | re.DOTALL)
    if fenced:
        candidates.append(fenced.group(1))
    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end > start:
        candidates.append(text[start : end + 1])

    for candidate in candidates:
        try:
            parsed = json.loads(candidate)
        except (json.JSONDecodeError, TypeError):
            continue
        if isinstance(parsed, dict):
            return parsed
    return None
