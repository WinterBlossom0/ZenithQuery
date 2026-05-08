"""ExplainService — ``/explain`` use case.

Implements the Service Layer pattern for post-hoc trace inspection.
Translates the ``TraceRepository.get`` ``KeyError`` miss into the
single ``HTTPException(404)`` boundary for the ``POST /explain``
adapter.
"""

from __future__ import annotations

from dataclasses import asdict

from fastapi import HTTPException

from ...core.container import Container
from ..schemas.explain import ExplainRequest, ExplainResponse


class ExplainService:
    """Service Layer: lookup stored explainability traces.

    Implements the Service Layer pattern. Looks up a previously-issued
    diagnostic trace in the ``TraceRepository`` and returns the
    canonical ``ExplainResponse`` shape.

    Thread-safety:
        Not thread-safe. The underlying ``TraceRepository`` is an
        in-process dict without internal locking; call from a single
        worker at a time.

    Attributes:
        _c: The composition-root ``Container`` instance used to access
            the shared ``TraceRepository``.
    """

    def __init__(self, container: Container) -> None:
        """Initialize the service with the composition-root container.

        Args:
            container: The shared ``Container`` instance.
        """
        self._c = container

    def run(self, request: ExplainRequest) -> ExplainResponse:
        """Return the stored trace for ``request.query_id``.

        Args:
            request: The validated ``ExplainRequest`` carrying the
                ``query_id`` to look up.

        Returns:
            An ``ExplainResponse`` with the trace's current status,
            the ordered timeline, the serialized explainability
            payload, and the serialized hypotheses payload.

        Raises:
            HTTPException: 404 when ``query_id`` has no record in the
                repository. The underlying ``KeyError`` is converted
                here at the single service-layer boundary.
        """
        try:
            record = self._c.trace_repository.get(request.query_id)
        except KeyError as exc:
            raise HTTPException(
                status_code=404, detail="query_id not found"
            ) from exc
        return ExplainResponse(
            query_id=request.query_id,
            status=record.status,
            timeline=[asdict(e) for e in record.timeline],
            explainability=record.explainability,
            hypotheses=record.hypotheses,
        )
