"""Repositories package — in-process state stores for API resources.

Convenience re-exports for the two Repository-pattern stores that back
the API layer: ``TraceRepository`` for per-query diagnostic traces and
``ChatHistoryRepository`` for per-session conversation history.

Example:
    >>> from diagnostic_rag.api.repositories import TraceRepository
    >>> repo = TraceRepository()
    >>> record = repo.create("q1", "chest pain", session_id=None)
"""

from __future__ import annotations

from .chat_history_repository import ChatHistoryRepository
from .trace_repository import TraceEvent, TraceRecord, TraceRepository

__all__ = [
    "ChatHistoryRepository",
    "TraceEvent",
    "TraceRecord",
    "TraceRepository",
]
