"""API tests using a mocked pipeline (no database or Ollama required)."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
from fastapi.testclient import TestClient

from api.main import create_app
from app.memory import ConversationMemory


class FakePipeline:
    """Minimal pipeline surface used by the HTTP layer."""

    def __init__(self) -> None:
        self.memory = ConversationMemory(max_turns=5)
        self.schema = SimpleNamespace(
            public=lambda: {
                "dialect": "sqlite",
                "tables": [
                    {
                        "name": "Customer",
                        "columns": [
                            {
                                "name": "CustomerId",
                                "type": "INTEGER",
                                "nullable": False,
                                "primary_key": True,
                            }
                        ],
                        "foreign_keys": [],
                    }
                ],
            }
        )

    def ask(
        self, question: str, session_id: str | None = None, model: str | None = None
    ) -> dict[str, Any]:
        """Return a canned successful answer."""
        resolved_session = session_id or "test-session"
        self.memory.add_turn(resolved_session, question, "SELECT COUNT(*) FROM Customer")
        return {
            "question": question,
            "session_id": resolved_session,
            "answerable": True,
            "sql": "SELECT COUNT(*) AS n FROM Customer",
            "columns": ["n"],
            "rows": [[3]],
            "row_count": 1,
            "summary": "There are 3 customers.",
            "chart": {"chart": "table", "x": None, "y": None},
            "attempts": 1,
            "timings": {"total_ms": 12.5},
            "tables_used": ["Customer"],
            "error": None,
        }

    def health(self) -> dict[str, Any]:
        """Return a healthy canned status."""
        return {
            "status": "ok",
            "database": True,
            "ollama": False,
            "model": "fake-model",
            "dialect": "sqlite",
            "tables": 1,
            "version": "1.0.0",
        }


@pytest.fixture()
def client() -> TestClient:
    """Test client bound to an app with an injected fake pipeline."""
    return TestClient(create_app(FakePipeline()))


def test_root(client: TestClient) -> None:
    response = client.get("/")
    assert response.status_code == 200
    assert response.json()["name"] == "nl2sql-ollama"


def test_health(client: TestClient) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    payload = response.json()
    assert payload["database"] is True
    assert payload["status"] == "ok"
    assert payload["version"] == "1.0.0"


def test_ask_returns_pipeline_payload(client: TestClient) -> None:
    response = client.post("/ask", json={"question": "How many customers?"})
    assert response.status_code == 200
    payload = response.json()
    assert payload["sql"].startswith("SELECT")
    assert payload["rows"] == [[3]]
    assert payload["session_id"] == "test-session"
    assert payload["chart"]["chart"] == "table"


def test_ask_rejects_blank_question(client: TestClient) -> None:
    response = client.post("/ask", json={"question": "   "})
    assert response.status_code == 400


def test_ask_rejects_empty_question(client: TestClient) -> None:
    response = client.post("/ask", json={"question": ""})
    assert response.status_code == 422


def test_schema(client: TestClient) -> None:
    response = client.get("/schema")
    assert response.status_code == 200
    payload = response.json()
    assert payload["dialect"] == "sqlite"
    assert payload["tables"][0]["name"] == "Customer"


def test_history_after_ask(client: TestClient) -> None:
    client.post("/ask", json={"question": "How many customers?", "session_id": "abc"})
    response = client.get("/history", params={"session_id": "abc"})
    assert response.status_code == 200
    payload = response.json()
    assert payload["session_id"] == "abc"
    assert payload["turns"][0]["question"] == "How many customers?"


def test_history_requires_session_id(client: TestClient) -> None:
    response = client.get("/history")
    assert response.status_code == 422
