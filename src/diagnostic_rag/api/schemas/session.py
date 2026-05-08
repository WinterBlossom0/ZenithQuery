"""Pydantic schemas for the session-management endpoints.

Defines request and response contracts for the six session routes:
``/session/create``, ``/session/turn``, ``/session/resolve``,
``/session/{id}``, ``/session/{id}/history``, and ``/sessions``.

Request models preserve the pre-refactor validators exactly
(``ge``/``le`` on age, ``pattern`` on sex and role,
``max_length``/``min_length`` on free-text) per Req 17.3. Response
models use ``ConfigDict(extra="allow")`` during the strangler
migration because the current handlers return loose dicts derived from
``dataclasses.asdict(profile)``; the full typed lock-down happens in a
later step when the session handlers are migrated to
``SessionService``.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class SessionCreateRequest(BaseModel):
    """Pydantic request contract for ``POST /session/create``."""

    age: int | None = Field(None, ge=0, le=130)
    sex: str | None = Field(None, pattern="^(male|female|other)$")
    chief_complaint: str = Field(default="", max_length=1000)


class SessionTurnRequest(BaseModel):
    """Pydantic request contract for ``POST /session/turn``."""

    session_id: str
    role: str = Field(..., pattern="^(user|assistant)$")
    content: str = Field(..., min_length=1)


class SessionResolveRequest(BaseModel):
    """Pydantic request contract for ``POST /session/resolve``."""

    session_id: str
    final_diagnosis: str = Field(..., min_length=1)
    evidence_trail: list[str] = Field(default_factory=list)


class PatientProfileResponse(BaseModel):
    """Pydantic response envelope carrying the full patient profile.

    Mirrors ``PatientProfile`` from ``session/patient_session.py``.
    Uses ``extra="allow"`` until the session handlers are migrated to
    the Service Layer in a later step.
    """

    model_config = ConfigDict(extra="allow")

    session_id: str


class SessionCreateResponse(BaseModel):
    """Pydantic response envelope for ``POST /session/create``."""

    model_config = ConfigDict(extra="allow")

    session_id: str
    profile: dict[str, Any]


class SessionTurnResponse(BaseModel):
    """Pydantic response envelope for ``POST /session/turn``."""

    model_config = ConfigDict(extra="allow")

    session_id: str
    profile: dict[str, Any]


class SessionResolveResponse(BaseModel):
    """Pydantic response envelope for ``POST /session/resolve``."""

    model_config = ConfigDict(extra="allow")

    case_id: str
    session_id: str
    final_diagnosis: str
    episodic_memory_updated: bool


class ChatHistoryResponse(BaseModel):
    """Pydantic response envelope for ``GET /session/{id}/history``."""

    model_config = ConfigDict(extra="allow")

    session_id: str
    turns: list[dict[str, Any]]


class SessionSummary(BaseModel):
    """Per-row summary model used by ``SessionListResponse``."""

    model_config = ConfigDict(extra="allow")

    session_id: str


class SessionListResponse(BaseModel):
    """Pydantic response envelope for ``GET /sessions``."""

    model_config = ConfigDict(extra="allow")

    sessions: list[dict[str, Any]]
