"""TraceRepository — in-process store of per-query diagnostic traces.

This module implements the Repository pattern over a plain in-process
``dict`` keyed by ``query_id``. The repository is the authoritative
owner of trace state during a single FastAPI process lifetime; swapping
the backing store to a persistent database later requires no change to
any service-layer code that depends on this module.

Invariants:
    * ``get(query_id)`` raises the built-in ``KeyError`` on miss — never
      returns a default, never raises a custom exception (Req 8.3).
    * The timeline is append-only; recorded events are never removed or
      mutated.
    * ``updated_at_ms`` is refreshed on every ``record_event`` call.
    * No ``try``/``except`` appears in this module: every failure mode
      (missing ``query_id``, type mismatch) propagates as the native
      Python exception so the strict-mode handler can observe it.

Thread-safety:
    NOT thread-safe. The process-wide single Container instance is
    accessed from one FastAPI worker at a time; concurrent access to a
    single ``TraceRepository`` is undefined behaviour. If multi-worker
    deployment becomes necessary, replace this class with a
    synchronized implementation (``threading.Lock`` per ``query_id``)
    or a persistent store.

Example:
    >>> repo = TraceRepository()
    >>> record = repo.create(query_id="q1", query="chest pain", session_id=None)
    >>> repo.record_event("q1", "router", "Starting router", elapsed_ms=1.5)
    >>> repo.set_status("q1", "complete")
    >>> assert repo.get("q1").status == "complete"
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any


@dataclass
class TraceEvent:
    """One timeline entry for a diagnostic trace.

    Implements the Repository pattern's value-object component — a plain
    data record with no behaviour, appended to ``TraceRecord.timeline``.

    Attributes:
        stage: Short stage name (e.g., ``"router"``, ``"retrieval"``,
            ``"hypothesis"``). Drives UI grouping of timeline events.
        message: Human-readable description of the event.
        elapsed_ms: Wall-clock milliseconds since the trace started.
    """

    stage: str
    message: str
    elapsed_ms: float


@dataclass
class TraceRecord:
    """Full per-query diagnostic trace.

    Value-object component of the Repository pattern. Carries the full
    observable state of one diagnostic pipeline run — status, timeline
    of stage events, hypothesis payload, and explainability payload.

    Attributes:
        query_id: Canonical trace identifier (client-supplied or
            server-generated UUID).
        query: Original user query text for this trace.
        session_id: Associated patient session identifier, or ``None``
            when the trace is not tied to a session.
        status: Lifecycle status. One of ``"running"``, ``"complete"``,
            or ``"error"``.
        started_at_ms: ``time.perf_counter() * 1000`` captured at
            ``TraceRepository.create`` time.
        updated_at_ms: ``elapsed_ms`` of the most recent event, updated
            on every ``record_event`` call.
        timeline: Append-only list of ``TraceEvent`` entries in order
            of occurrence.
        hypotheses: Serialized hypothesis payload, populated by
            ``TraceRepository.set_hypotheses``. Shape matches the
            ``hypotheses`` key of the ``/diagnose`` response.
        explainability: Serialized 11-key explainability payload,
            populated by ``TraceRepository.set_explainability``. Shape
            matches the ``explainability`` key of the ``/diagnose``
            response.
    """

    query_id: str
    query: str
    session_id: str | None
    status: str = "running"
    started_at_ms: float = 0.0
    updated_at_ms: float = 0.0
    timeline: list[TraceEvent] = field(default_factory=list)
    hypotheses: dict[str, Any] = field(default_factory=dict)
    explainability: dict[str, Any] = field(default_factory=dict)


class TraceRepository:
    """Repository over an in-process ``dict`` of ``TraceRecord`` entries.

    Implements the Repository pattern: the backing store is hidden
    behind a small set of named methods (``create``, ``get``,
    ``record_event``, ``set_status``, ``set_explainability``,
    ``set_hypotheses``). Services never touch the underlying dict; they
    interact with records exclusively through this interface. This keeps
    the choice of backing store (in-process dict today, persistent
    database later) invisible to every caller.

    Thread-safety:
        NOT thread-safe. The repository is designed for the process-wide
        single Container instance in a single-worker FastAPI deployment;
        concurrent mutation from multiple workers is undefined
        behaviour. See the module docstring for the upgrade path.
    """

    def __init__(self) -> None:
        """Initialize an empty repository.

        The backing dict starts empty; records are added via
        ``create``. No eager resource acquisition happens here, so the
        repository is safe to construct during ``Container.__init__``.
        """
        self._store: dict[str, TraceRecord] = {}

    def create(
        self, query_id: str, query: str, session_id: str | None
    ) -> TraceRecord:
        """Insert a new ``TraceRecord`` with ``status="running"``.

        The new record's ``started_at_ms`` is captured from
        ``time.perf_counter() * 1000`` so later ``elapsed_ms`` values
        recorded by ``record_event`` share the same clock origin.

        Args:
            query_id: Canonical trace identifier. Callers must ensure
                uniqueness; duplicate keys overwrite the existing
                record.
            query: Raw user query text for this trace.
            session_id: Associated session identifier, or ``None`` when
                the trace is not tied to a session.

        Returns:
            The newly inserted ``TraceRecord``.
        """
        record = TraceRecord(
            query_id=query_id,
            query=query,
            session_id=session_id,
            started_at_ms=time.perf_counter() * 1000,
        )
        self._store[query_id] = record
        return record

    def get(self, query_id: str) -> TraceRecord:
        """Return the ``TraceRecord`` for the given ``query_id``.

        Args:
            query_id: Canonical trace identifier.

        Returns:
            The stored ``TraceRecord``.

        Raises:
            KeyError: If ``query_id`` has no record in the store. Per
                Req 8.3, the built-in ``KeyError`` is raised unchanged —
                not a custom exception, not a default return value. The
                service layer converts this to ``HTTPException(404)``
                at its single boundary.
        """
        return self._store[query_id]

    def record_event(
        self, query_id: str, stage: str, message: str, elapsed_ms: float
    ) -> None:
        """Append a ``TraceEvent`` to the record's timeline.

        Also refreshes ``updated_at_ms`` with ``elapsed_ms`` so callers
        can poll the most recent activity timestamp directly from the
        record.

        Args:
            query_id: Canonical trace identifier.
            stage: Stage name for the event (e.g., ``"router"``).
            message: Human-readable event description.
            elapsed_ms: Wall-clock milliseconds since the trace
                started.

        Raises:
            KeyError: If ``query_id`` has no record in the store.
        """
        self._store[query_id].timeline.append(
            TraceEvent(stage=stage, message=message, elapsed_ms=elapsed_ms)
        )
        self._store[query_id].updated_at_ms = elapsed_ms

    def set_status(self, query_id: str, status: str) -> None:
        """Update the lifecycle status of a record.

        Args:
            query_id: Canonical trace identifier.
            status: New status. Typical values are ``"running"``,
                ``"complete"``, or ``"error"``.

        Raises:
            KeyError: If ``query_id`` has no record in the store.
        """
        self._store[query_id].status = status

    def set_explainability(
        self, query_id: str, explainability: dict[str, Any]
    ) -> None:
        """Replace the record's serialized explainability payload.

        Args:
            query_id: Canonical trace identifier.
            explainability: Full 11-key explainability payload as
                produced by ``ExplainabilityOrchestrator.run_all``.

        Raises:
            KeyError: If ``query_id`` has no record in the store.
        """
        self._store[query_id].explainability = explainability

    def set_hypotheses(
        self, query_id: str, hypotheses: dict[str, Any]
    ) -> None:
        """Replace the record's serialized hypotheses payload.

        Args:
            query_id: Canonical trace identifier.
            hypotheses: Hypotheses payload with the canonical
                ``{"suspected": ..., "dangerous_mimic": ...}`` shape
                used by the ``/diagnose`` response.

        Raises:
            KeyError: If ``query_id`` has no record in the store.
        """
        self._store[query_id].hypotheses = hypotheses
