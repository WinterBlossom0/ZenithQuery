"""Schemas package — Pydantic request and response contracts for the API.

Convenience re-exports for the Pydantic models that back the
FastAPI route handlers. One file per resource
(``diagnose``, ``explain``, ``session``, ``corpus``, ``health``) plus
the typed 11-key ``explainability`` payload.

Example:
    >>> from diagnostic_rag.api.schemas import DiagnoseRequest
    >>> request = DiagnoseRequest(query="chest pain", top_k=16)
"""

from __future__ import annotations

from .corpus import (
    CorpusStatsResponse,
    CorpusUpdateRequest,
    CorpusUpdateResponse,
)
from .diagnose import (
    ClarificationResponse,
    DiagnoseRequest,
    DiagnoseResponse,
    DirectAnswerResponse,
    QueryRequest,
    RagNoResultsResponse,
)
from .explain import ExplainRequest, ExplainResponse
from .explainability import (
    ContrastiveAlignmentPayload,
    ContrastiveItem,
    CounterfactualRetrievalPayload,
    EvidenceConsensusPayload,
    ExplainabilityPayload,
    IntegratedEvidenceChunk,
    IntegratedEvidencePayload,
    NnlsChunk,
    NnlsPayload,
    ParaphraseResult,
    ParaphraseStabilityPayload,
    PerturbationAttribution,
    PerturbationPayload,
    ShapleyChunk,
    ShapleyPayload,
    SourceAttributionItem,
    SourceAttributionPayload,
    SymptomImportancePayload,
    TokenOcclusionPayload,
    TokenOcclusionToken,
)
from .health import HealthResponse
from .session import (
    ChatHistoryResponse,
    PatientProfileResponse,
    SessionCreateRequest,
    SessionCreateResponse,
    SessionListResponse,
    SessionResolveRequest,
    SessionResolveResponse,
    SessionSummary,
    SessionTurnRequest,
    SessionTurnResponse,
)

__all__ = [
    # diagnose
    "ClarificationResponse",
    "DiagnoseRequest",
    "DiagnoseResponse",
    "DirectAnswerResponse",
    "QueryRequest",
    "RagNoResultsResponse",
    # explain
    "ExplainRequest",
    "ExplainResponse",
    # explainability
    "ContrastiveAlignmentPayload",
    "ContrastiveItem",
    "CounterfactualRetrievalPayload",
    "EvidenceConsensusPayload",
    "ExplainabilityPayload",
    "IntegratedEvidenceChunk",
    "IntegratedEvidencePayload",
    "NnlsChunk",
    "NnlsPayload",
    "ParaphraseResult",
    "ParaphraseStabilityPayload",
    "PerturbationAttribution",
    "PerturbationPayload",
    "ShapleyChunk",
    "ShapleyPayload",
    "SourceAttributionItem",
    "SourceAttributionPayload",
    "SymptomImportancePayload",
    "TokenOcclusionPayload",
    "TokenOcclusionToken",
    # session
    "ChatHistoryResponse",
    "PatientProfileResponse",
    "SessionCreateRequest",
    "SessionCreateResponse",
    "SessionListResponse",
    "SessionResolveRequest",
    "SessionResolveResponse",
    "SessionSummary",
    "SessionTurnRequest",
    "SessionTurnResponse",
    # corpus
    "CorpusStatsResponse",
    "CorpusUpdateRequest",
    "CorpusUpdateResponse",
    # health
    "HealthResponse",
]
