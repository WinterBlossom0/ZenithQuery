"""HealthService — ``/health`` use case.

Implements the Service Layer pattern. Aggregates per-component stats
from the composition-root ``Container`` into a single
``HealthResponse`` envelope for the health-check endpoint.
"""

from __future__ import annotations

from ...core.container import Container
from ...core.settings import settings
from ..schemas.health import HealthResponse


class HealthService:
    """Service Layer: system health aggregator.

    Implements the Service Layer pattern. Collects component-level
    ``stats()`` dicts from the embedding engine, knowledge retriever,
    episodic retriever, and session manager, plus static metadata
    about the shared LLM engine, and packages them into a single
    ``HealthResponse`` for the ``GET /health`` adapter.

    Thread-safety:
        Not thread-safe. Intended to be called from one request at a
        time. The underlying components may cache mutable state (model
        pools, torch caches) that is not guaranteed safe for concurrent
        access; the single-worker FastAPI deployment serializes calls
        in practice.

    Attributes:
        _c: The composition-root ``Container`` instance used to access
            shared components via its ``@cached_property`` slots.
    """

    def __init__(self, container: Container) -> None:
        """Initialize the service with the composition-root container.

        Args:
            container: The shared ``Container`` instance supplied by
                the FastAPI dependency provider.
        """
        self._c = container

    def run(self) -> HealthResponse:
        """Return aggregated system health with per-component stats.

        Pulls ``.stats()`` from each major component in the container
        and packages the results into a ``HealthResponse`` with the
        canonical ``status``/``system``/``version``/``components`` keys.

        Returns:
            A ``HealthResponse`` containing:
                * ``status``: ``"ok"`` when all components responded.
                * ``system``: ``"DiagnosticRAG"``.
                * ``version``: The current API version string.
                * ``components``: A dict mapping each component name
                  (``embedding_engine``, ``knowledge_retriever``,
                  ``episodic_retriever``, ``session_manager``,
                  ``llm_engine``) to its stats payload.
        """
        return HealthResponse(
            status="ok",
            system="DiagnosticRAG",
            version="1.1.0",
            components={
                "embedding_engine": self._c.embedding_engine.stats(),
                "knowledge_retriever": self._c.knowledge_retriever.stats(),
                "episodic_retriever": self._c.episodic_retriever.stats(),
                "session_manager": self._c.session_manager.stats(),
                "llm_engine": {
                    "status": "shared_single_instance",
                    "model_profile": settings.llm_model_profile,
                    "model_repo": settings.llm_model_hf_id,
                    "context_length": settings.context_length,
                    "turbo_quant_bits": settings.turbo_quant_bits,
                },
            },
        )
