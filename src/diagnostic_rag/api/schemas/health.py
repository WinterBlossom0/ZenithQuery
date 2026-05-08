"""Pydantic schema for the ``/health`` endpoint.

Defines the response contract for ``GET /health``. The response uses
``ConfigDict(extra="allow")`` during the strangler migration because
the current handler assembles the ``components`` payload from
heterogeneous ``.stats()`` dicts across the embedding engine, both
retrievers, the session manager, and the LLM engine; the full typed
lock-down happens in a later migration step (Req 10.1).
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict


class HealthResponse(BaseModel):
    """Pydantic response envelope for ``GET /health``."""

    model_config = ConfigDict(extra="allow")

    status: str
    system: str
    version: str
    components: dict[str, Any]
