"""ChatHistoryRepository — SQLite-backed per-session chat history store.

This module implements the Repository pattern over the existing
``session_turns`` table in the patient-session database. Each value
is an ordered list of ``{"role": ..., "content": ...}`` turns
accumulated across one patient session.

Invariants:
    * ``get`` returns a copy of the stored list, not a reference, so
      callers may mutate the result without affecting repository
      state.
    * An empty list from ``get`` is the legitimate representation of a
      new session with no turns yet — NOT a Clinical_Field fallback.
    * ``reset`` is idempotent; deleting an unknown session is a no-op.
    * Persistence is synchronous: every ``append`` is durable by the
      time the call returns.

Thread-safety:
    Thread-safe for concurrent reads. Writes serialize through SQLite
    WAL mode. Appropriate for single-worker FastAPI deployments.

Example:
    >>> repo = ChatHistoryRepository(session_manager)
    >>> repo.append("s1", "user", "chest pain for 2 hours")
    >>> repo.append("s1", "assistant", "Describe the pain character.")
    >>> history = repo.get("s1")
    >>> assert len(history) == 2
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ...session.patient_session import PatientSessionManager


class ChatHistoryRepository:
    """Repository over the ``session_turns`` SQLite table.

    Implements the Repository pattern: the backing store is hidden
    behind ``append``, ``get``, ``get_recent``, and ``reset``.
    Service-layer callers never touch SQL directly.

    Thread-safety:
        Thread-safe for concurrent reads via SQLite WAL mode. Writes
        serialize on the database file.
    """

    def __init__(self, session_manager: "PatientSessionManager") -> None:
        """Initialize the repository backed by a session manager.

        Args:
            session_manager: The shared ``PatientSessionManager`` that
                owns the ``session_turns`` table.
        """
        self._sessions = session_manager

    def append(self, session_id: str, role: str, content: str) -> None:
        """Append one turn to the session's history.

        Persists the turn to the ``session_turns`` table and
        increments the session's ``turn_count``. Safe to call for
        brand-new sessions; the underlying manager creates a row
        lazily through ``update_from_turn``.

        Args:
            session_id: Patient session identifier.
            role: Conversation role, typically ``"user"`` or
                ``"assistant"``. Enforced by the Pydantic schema at
                the HTTP boundary; enforced here by the SQLite
                ``CHECK`` constraint.
            content: Turn text.
        """
        self._sessions.update_from_turn(
            session_id, role, content, extracted={}
        )

    def get(self, session_id: str) -> list[dict[str, str]]:
        """Return the full turn list for ``session_id``.

        An empty list is the legitimate representation of a new
        session with no turns yet.

        Args:
            session_id: Patient session identifier.

        Returns:
            A list of ``{"role": ..., "content": ...}`` dicts in turn
            order. An empty list when the session has no history.
        """
        return list(self._sessions.get_conversation_history(session_id))

    def get_recent(
        self, session_id: str, limit: int = 10
    ) -> list[dict[str, str]]:
        """Return the most recent N turns for ``session_id``.

        Args:
            session_id: Patient session identifier.
            limit: Maximum number of turns to return, ordered oldest
                to newest (so the returned list preserves conversation
                order when fed straight into an LLM prompt).

        Returns:
            A list of up to ``limit`` ``{"role", "content"}`` dicts in
            chronological order.
        """
        turns = self._sessions.get_conversation_history(session_id)
        return turns[-limit:] if limit > 0 else list(turns)

    def reset(self, session_id: str) -> None:
        """Drop all history for a session.

        Idempotent: calling ``reset`` on an unknown session is a no-op
        and does not raise. Delegates to ``delete_session`` so all
        related rows (turns, symptoms, differentials, hypotheses)
        cascade-delete together.

        Args:
            session_id: Patient session identifier.
        """
        self._sessions.delete_session(session_id)
