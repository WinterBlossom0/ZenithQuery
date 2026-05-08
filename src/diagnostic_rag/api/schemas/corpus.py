"""Pydantic schemas for the corpus-management endpoints.

Defines request and response contracts for ``POST /corpus/update`` and
``GET /corpus/stats``.

``CorpusUpdateRequest`` preserves the pre-refactor validator exactly
(``max_per_query: int`` with ``ge=1``, ``le=50``, default ``15``) per
Req 17.5. Response models use ``ConfigDict(extra="allow")`` during the
strangler migration because the current handlers return loose dicts
built from ``UpdateReport`` attributes; the full typed lock-down
happens in a later migration step.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class CorpusUpdateRequest(BaseModel):
    """Pydantic request contract for ``POST /corpus/update``."""

    max_per_query: int = Field(default=15, ge=1, le=50)


class CorpusUpdateResponse(BaseModel):
    """Pydantic response envelope for ``POST /corpus/update``."""

    model_config = ConfigDict(extra="allow")

    new_papers: int
    duplicates_skipped: int
    contradictions_found: int
    papers_superseded: int
    index_rebuilt: bool
    details: list[str]
    errors: list[str]
    timestamp: str


class CorpusStatsResponse(BaseModel):
    """Pydantic response envelope for ``GET /corpus/stats``."""

    model_config = ConfigDict(extra="allow")

    total_documents: int
    total_chunks: int
    embedding_dim: int
    corpus_path: str
