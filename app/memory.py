"""Per-session conversation memory holding the last N question/SQL turns."""

from __future__ import annotations

import threading
from collections import deque
from dataclasses import dataclass
from datetime import UTC, datetime


@dataclass(frozen=True, slots=True)
class Turn:
    """A successful question/SQL pair."""

    question: str
    sql: str
    timestamp: str

    def as_dict(self) -> dict[str, str]:
        """JSON-safe representation."""
        return {
            "question": self.question,
            "sql": self.sql,
            "timestamp": self.timestamp,
        }


class ConversationMemory:
    """Thread-safe, in-process conversation history keyed by session id."""

    def __init__(self, max_turns: int = 5) -> None:
        self.max_turns = max(0, max_turns)
        self._lock = threading.Lock()
        self._sessions: dict[str, deque[Turn]] = {}

    def add_turn(self, session_id: str, question: str, sql: str) -> None:
        """Append a successful turn, evicting the oldest when full."""
        if self.max_turns == 0:
            return
        turn = Turn(
            question=question,
            sql=sql,
            timestamp=datetime.now(UTC).isoformat(timespec="seconds"),
        )
        with self._lock:
            turns = self._sessions.setdefault(session_id, deque(maxlen=self.max_turns))
            turns.append(turn)

    def history(self, session_id: str, limit: int | None = None) -> list[dict[str, str]]:
        """Return past turns, oldest first."""
        with self._lock:
            turns = list(self._sessions.get(session_id, ()))
        if limit is not None:
            turns = turns[-limit:]
        return [turn.as_dict() for turn in turns]

    def clear(self, session_id: str) -> None:
        """Forget one session."""
        with self._lock:
            self._sessions.pop(session_id, None)

    def clear_all(self) -> None:
        """Forget every session."""
        with self._lock:
            self._sessions.clear()

    def sessions(self) -> list[str]:
        """List active session ids."""
        with self._lock:
            return sorted(self._sessions)
