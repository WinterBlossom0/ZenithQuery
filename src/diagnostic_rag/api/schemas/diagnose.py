"""Pydantic response and request schemas for the ``/diagnose`` use case.

Defines the Pydantic contract for the diagnostic pipeline endpoints:
``DiagnoseRequest`` and ``QueryRequest`` for input validation, plus the
four possible response envelopes — ``DiagnoseResponse`` for the full
RAG branch, ``DirectAnswerResponse`` for the router's direct path,
``ClarificationResponse`` for the clarification path, and
``RagNoResultsResponse`` for the empty-retrieval path (per Req 11.4,
11.5).

During the strangler migration, ``DiagnoseResponse`` uses
``ConfigDict(extra="allow")`` so the current handler's loose response
dict keeps validating unchanged (byte-compat per Req 10.2). The full
typed lock-down to ``extra="forbid"`` happens once all attributor
payloads are confirmed exact in a later step. The non-RAG responses
already match a strict shape and use ``extra="forbid"`` immediately
(per Req 11.4 — those payloads must omit ``explainability``,
``hypotheses``, ``evidence``, and ``verification``).

Field constraints on request models preserve the pre-refactor
validators exactly (Req 17.1) — ``min_length``, ``ge``, ``le``, and
seed upper bound.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class DiagnoseRequest(BaseModel):
    """Pydantic request contract for ``POST /diagnose``.

    Preserves every field and every validator from the pre-refactor
    inline definition in ``api/server.py`` (Req 17.1).
    """

    query: str = Field(
        ..., min_length=1, description="Patient presentation or question"
    )
    session_id: str | None = Field(
        None, description="Existing session ID (creates new if None)"
    )
    top_k: int = Field(
        default=20,
        ge=8,
        le=32,
        description="Number of knowledge base results (8-32, multiples of 4)",
    )
    episodic_top_k: int = Field(
        default=3, ge=0, le=10, description="Number of episodic case results"
    )
    max_tokens: int = Field(
        default=32768, ge=64, le=32768, description="Max generation tokens"
    )
    query_id: str | None = Field(
        None, description="Client-provided trace ID for live progress polling"
    )
    seed: int = Field(
        default=0,
        ge=0,
        le=2**31 - 1,
        description="Reproducibility seed for explainability suite",
    )


class QueryRequest(BaseModel):
    """Pydantic request contract for the legacy ``POST /query`` alias.

    Identical field set to the pre-refactor legacy request used by
    older clients; the handler internally promotes this into a
    ``DiagnoseRequest``.
    """

    query: str = Field(..., min_length=1)
    top_k: int = Field(default=20, ge=8, le=32)
    session_id: str | None = None


class DiagnoseResponse(BaseModel):
    """Pydantic response envelope for the RAG branch of ``/diagnose``.

    This is the top-level response contract. During the strangler
    migration the model is intentionally permissive
    (``extra="allow"``) so the current handler's loose response dict
    validates without shape changes (byte-compat per Req 10.2). The
    typed 11-key ``explainability`` field is defined in
    ``schemas.explainability`` and will be plumbed into this model in
    a later migration step.
    """

    model_config = ConfigDict(extra="allow")

    query_id: str
    session_id: str
    query: str
    answer: str
    route: str
    hypotheses: Any = None
    evidence: Any = None
    verification: Any = None
    explainability: Any = None
    patient_profile: Any = None
    memory_update: Any = None
    performance: Any = None


class DirectAnswerResponse(BaseModel):
    """Pydantic response envelope for the router's direct-answer path.

    Per Req 11.4, the direct path MUST omit ``explainability``,
    ``hypotheses``, ``evidence``, and ``verification``. This model
    uses ``extra="forbid"`` to enforce that statically.
    """

    model_config = ConfigDict(extra="forbid")

    query_id: str
    session_id: str
    query: str
    answer: str
    route: Literal["direct"] = "direct"
    performance: dict[str, Any]


class ClarificationResponse(BaseModel):
    """Pydantic response envelope for the router's clarification path.

    Per Req 11.4, the clarification path MUST omit the four analysis
    keys; this model enforces the omission via ``extra="forbid"``.
    """

    model_config = ConfigDict(extra="forbid")

    query_id: str
    session_id: str
    query: str
    answer: str
    route: Literal["clarification"] = "clarification"
    needs_clarification: bool = True
    performance: dict[str, Any]


class RagNoResultsResponse(BaseModel):
    """Pydantic response envelope for the RAG-no-results path.

    Returned when retrieval yields zero chunks (Req 11.5). Like the
    other non-RAG branches, it omits ``explainability``,
    ``hypotheses``, ``evidence``, and ``verification``.
    """

    model_config = ConfigDict(extra="forbid")

    query_id: str
    session_id: str
    query: str
    answer: str
    route: Literal["rag_no_results"] = "rag_no_results"
    performance: dict[str, Any]
