"""
DiagnosticRAG API Server — Production FastAPI application.

Endpoints:
    POST /diagnose           — Full diagnostic pipeline with competing hypotheses
    POST /session/create     — Create a new patient session
    POST /session/turn       — Add a conversation turn (auto-updates profile)
    POST /session/resolve    — Resolve a case (embeds into episodic memory)
    GET  /session/{id}       — Get patient profile
    GET  /session/{id}/history — Get conversation history
    GET  /sessions           — List recent sessions
    POST /corpus/update      — Fetch new papers from PubMed
    GET  /corpus/stats       — Corpus statistics
    GET  /health             — System health check
"""

from __future__ import annotations

import logging

from fastapi import Depends, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.requests import Request
from fastapi.responses import JSONResponse

from ..core.container import Container
from ..core.settings import settings
from .schemas.corpus import CorpusUpdateRequest
from .schemas.diagnose import DiagnoseRequest, QueryRequest
from .schemas.explain import ExplainRequest
from .schemas.session import (
    SessionCreateRequest,
    SessionResolveRequest,
    SessionTurnRequest,
)
from .services import (
    CorpusService,
    DiagnoseService,
    ExplainService,
    HealthService,
    SessionService,
)

logger = logging.getLogger(__name__)

# ─── Composition-root Container + FastAPI dependency provider ─────────────

_container = Container()


def get_container() -> Container:
    """FastAPI dependency provider — returns the process-wide Container.

    Returns:
        The module-level ``Container`` instance used to resolve every
        shared component (engines, retrievers, agents, repositories,
        orchestrator) via ``Depends(get_container)``.
    """
    return _container


# ─── FastAPI Application ──────────────────────────────────────────────────

app = FastAPI(
    title="DiagnosticRAG API",
    version="1.1.0",
    description=(
        "Production-grade diagnostic retrieval-augmented generation system. "
        "Non-gated local MoE GGUF inference + "
        "BioClinical ModernBERT encoder + dual retrieval + "
        "competing hypothesis engine."
    ),
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=list(settings.cors_origins),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ─── Strict Mode: Global Exception Handler ────────────────────────────────


@app.exception_handler(Exception)
async def _strict_mode_handler(request: Request, exc: Exception) -> JSONResponse:
    """Return structured JSON for unhandled exceptions; pass HTTPException through."""
    if isinstance(exc, HTTPException):
        detail = exc.detail
        return JSONResponse(
            status_code=exc.status_code,
            content={"detail": detail if isinstance(detail, (dict, str)) else str(detail)},
        )
    logger.exception("strict_mode: unhandled %s at %s", type(exc).__name__, request.url.path)
    return JSONResponse(
        status_code=500,
        content={
            "detail": {
                "component": "diagnostic_rag_api",
                "error_class": type(exc).__name__,
                "message": str(exc),
                "path": str(request.url.path),
            }
        },
    )


# ─── Adapters — one per endpoint, ≤4 lines each ──────────────────────────


@app.get("/health")
def health(container: Container = Depends(get_container)):
    """Adapter: HTTP GET /health → HealthService.

    Args:
        container: Injected composition-root container.

    Returns:
        A ``HealthResponse`` with system status and per-component stats.
    """
    return HealthService(container).run()


@app.post("/diagnose")
def diagnose(request: DiagnoseRequest, container: Container = Depends(get_container)):
    """Adapter: HTTP POST /diagnose → DiagnoseService.

    Args:
        request: Validated diagnostic request payload.
        container: Injected composition-root container.

    Returns:
        One of ``DiagnoseResponse``, ``DirectAnswerResponse``,
        ``ClarificationResponse``, or ``RagNoResultsResponse``
        depending on the pipeline branch taken.
    """
    return DiagnoseService(container).run(request)


@app.post("/query")
def query(request: QueryRequest, container: Container = Depends(get_container)):
    """Adapter: translates legacy POST /query to the /diagnose shape.

    Args:
        request: Legacy query request payload.
        container: Injected composition-root container.

    Returns:
        A diagnostic response envelope (same as ``/diagnose``).
    """
    return DiagnoseService(container).run(
        DiagnoseRequest(query=request.query, session_id=request.session_id, top_k=request.top_k)
    )


@app.post("/explain")
def explain(request: ExplainRequest, container: Container = Depends(get_container)):
    """Adapter: HTTP POST /explain → ExplainService.

    Args:
        request: Validated explain request carrying a ``query_id``.
        container: Injected composition-root container.

    Returns:
        An ``ExplainResponse`` with the stored trace data.
    """
    return ExplainService(container).run(request)


# ─── Session Endpoints ───────────────────────────────────────────────────


@app.post("/session/create")
def create_session(request: SessionCreateRequest, container: Container = Depends(get_container)):
    """Adapter: HTTP POST /session/create → SessionService.create.

    Args:
        request: Validated session creation request with optional demographics.
        container: Injected composition-root container.

    Returns:
        A ``SessionCreateResponse`` with the new session ID and profile.
    """
    return SessionService(container).create(request)


@app.post("/session/turn")
def add_turn(request: SessionTurnRequest, container: Container = Depends(get_container)):
    """Adapter: HTTP POST /session/turn → SessionService.add_turn.

    Args:
        request: Validated turn request with session ID, role, and content.
        container: Injected composition-root container.

    Returns:
        A ``SessionTurnResponse`` with the updated profile.
    """
    return SessionService(container).add_turn(request)


@app.post("/session/resolve")
def resolve_session(request: SessionResolveRequest, container: Container = Depends(get_container)):
    """Adapter: HTTP POST /session/resolve → SessionService.resolve.

    Args:
        request: Validated resolve request with diagnosis and evidence trail.
        container: Injected composition-root container.

    Returns:
        A ``SessionResolveResponse`` with the case ID and memory-update flag.
    """
    return SessionService(container).resolve(request)


@app.get("/session/{session_id}")
def get_session(session_id: str, container: Container = Depends(get_container)):
    """Adapter: HTTP GET /session/{id} → SessionService.get_profile.

    Args:
        session_id: Path parameter identifying the patient session.
        container: Injected composition-root container.

    Returns:
        A ``PatientProfileResponse`` with the full patient profile.
    """
    return SessionService(container).get_profile(session_id)


@app.get("/session/{session_id}/history")
def get_session_history(session_id: str, container: Container = Depends(get_container)):
    """Adapter: HTTP GET /session/{id}/history → SessionService.get_history.

    Args:
        session_id: Path parameter identifying the patient session.
        container: Injected composition-root container.

    Returns:
        A ``ChatHistoryResponse`` with the ordered conversation turns.
    """
    return SessionService(container).get_history(session_id)


@app.get("/sessions")
def list_sessions(limit: int = 50, container: Container = Depends(get_container)):
    """Adapter: HTTP GET /sessions → SessionService.list_recent.

    Args:
        limit: Maximum number of sessions to return (default 50).
        container: Injected composition-root container.

    Returns:
        A ``SessionListResponse`` with recent session summaries.
    """
    return SessionService(container).list_recent(limit)


@app.delete("/session/{session_id}")
def delete_session(session_id: str, container: Container = Depends(get_container)):
    """Adapter: HTTP DELETE /session/{id} → SessionService.delete.

    Args:
        session_id: Path parameter identifying the session to delete.
        container: Injected composition-root container.

    Returns:
        A dict with the deleted ``session_id`` and ``status``.
    """
    return SessionService(container).delete(session_id)


# ─── Corpus Endpoints ────────────────────────────────────────────────────


@app.post("/corpus/update")
def corpus_update(
    request: CorpusUpdateRequest | None = None,
    container: Container = Depends(get_container),
):
    """Adapter: HTTP POST /corpus/update → CorpusService.update.

    Args:
        request: Optional corpus update request with fetch-cap settings.
        container: Injected composition-root container.

    Returns:
        A ``CorpusUpdateResponse`` with fetch and index-rebuild results.
    """
    return CorpusService(container).update(request)


@app.get("/corpus/stats")
def corpus_stats(container: Container = Depends(get_container)):
    """Adapter: HTTP GET /corpus/stats → CorpusService.stats.

    Args:
        container: Injected composition-root container.

    Returns:
        A ``CorpusStatsResponse`` with corpus size and index metadata.
    """
    return CorpusService(container).stats()
