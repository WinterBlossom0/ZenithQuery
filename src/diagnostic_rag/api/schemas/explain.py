"""Pydantic schemas for the ``/explain`` endpoint.

Defines the request and response contracts for post-hoc inspection of a
previously-issued diagnostic trace. ``ExplainRequest`` carries only the
``query_id`` to look up; ``ExplainResponse`` mirrors the keys currently
returned by the pre-refactor handler (``query_id``, ``status``,
``timeline``, ``explainability``, ``hypotheses``) per Req 10.3.

The response uses ``extra="allow"`` during the strangler migration so
the current handler's loose dict validates unchanged; the typed
11-key ``explainability`` sub-schema is defined in
``schemas.explainability`` and will be substituted in once the full
attributor-payload shapes are locked down.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict


class ExplainRequest(BaseModel):
    """Pydantic request contract for ``POST /explain``."""

    query_id: str


class ExplainResponse(BaseModel):
    """Pydantic response envelope for ``POST /explain``.

    Keys preserve the pre-refactor shape exactly (Req 10.3). The
    strangler uses ``extra="allow"`` until the typed explainability
    sub-schema is plumbed through.
    """

    model_config = ConfigDict(extra="allow")

    query_id: str
    status: str
    timeline: list[Any]
    explainability: dict[str, Any]
    hypotheses: dict[str, Any]
