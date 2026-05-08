"""Services package — Service Layer use-case implementations.

One service class per HTTP use case. Each service takes the composition
root ``Container`` in ``__init__`` and exposes typed methods that the
FastAPI route handlers delegate to. Handlers never touch
``Container`` components directly; everything flows through a service.

Example:
    >>> from diagnostic_rag.api.services import DiagnoseService
    >>> service = DiagnoseService(container)
    >>> response = service.run(request)
"""

from __future__ import annotations

from .corpus_service import CorpusService
from .diagnose_service import DiagnoseService
from .explain_service import ExplainService
from .health_service import HealthService
from .session_service import SessionService

__all__ = [
    "CorpusService",
    "DiagnoseService",
    "ExplainService",
    "HealthService",
    "SessionService",
]
