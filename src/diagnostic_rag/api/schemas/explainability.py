"""Pydantic schemas for the typed 11-key explainability response payload.

This module defines the full typed response contract for the
``explainability`` key of ``DiagnoseResponse``. The payload has
exactly the eleven keys enumerated in
``provenance._registry.ATTRIBUTOR_NAMES`` — one sub-model per
attributor — wrapped in the aggregate ``ExplainabilityPayload``.

Field shapes match the JSON emitted by the current
``_run_explainability_suite`` in ``api/server.py``, which is the
source of truth during the strangler migration. To keep byte-compat
with that emission (Req 10.2) during the migration, every sub-model
uses ``ConfigDict(extra="allow")``. The aggregate
``ExplainabilityPayload`` is likewise permissive for now. This is a
temporary concession: once every attributor's serialized output is
confirmed exact, the lock-down to ``extra="forbid"`` (Req 9.7) will
land in a later step.

Per-chunk and per-item sub-sub-models carry the inner rows of each
payload (for example, ``ShapleyChunk`` is one row of
``ShapleyPayload.chunks``). The ``SourceAttributionItem`` sub-sub-model
is named deliberately to avoid collision with the unrelated
``SourceAttribution`` dataclass defined in
``provenance/source_linker.py``.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict


# ─── Per-chunk / per-item sub-sub-models ─────────────────────────────


class ShapleyChunk(BaseModel):
    """One row of ``ShapleyPayload.chunks`` — a per-chunk Shapley value."""

    model_config = ConfigDict(extra="allow")

    chunk_id: str
    title: str
    shapley_value: float
    standard_error: float
    rank: int


class IntegratedEvidenceChunk(BaseModel):
    """One row of ``IntegratedEvidencePayload.chunks``."""

    model_config = ConfigDict(extra="allow")

    chunk_id: str
    title: str
    entry_step: int
    path_contribution: float
    cumulative_contribution: float


class NnlsChunk(BaseModel):
    """One row of ``NnlsPayload.chunks`` — an NNLS decomposition weight."""

    model_config = ConfigDict(extra="allow")

    chunk_id: str
    title: str
    weight: float
    normalized_weight: float


class TokenOcclusionToken(BaseModel):
    """One row of ``TokenOcclusionPayload.tokens`` — a per-token score."""

    model_config = ConfigDict(extra="allow")

    position: int
    token_text: str
    grounding_score: float
    is_grounded: bool


class ParaphraseResult(BaseModel):
    """One row of ``ParaphraseStabilityPayload.paraphrases``."""

    model_config = ConfigDict(extra="allow")

    paraphrase_text: str
    jaccard: float
    kendall_tau: float
    new_chunk_ids: list[str]


class ContrastiveItem(BaseModel):
    """One row of ``ContrastiveAlignmentPayload.items``."""

    model_config = ConfigDict(extra="allow")

    symptom: str
    lean: str
    strength: float


class PerturbationAttribution(BaseModel):
    """One row of ``PerturbationPayload.attributions``."""

    model_config = ConfigDict(extra="allow")

    chunk_id: str
    title: str
    text_preview: str
    attribution_score: float
    rank: int
    answer_shift: float
    is_ghost: bool


class SourceAttributionItem(BaseModel):
    """One row of ``SourceAttributionPayload.attributions``.

    Named ``SourceAttributionItem`` to avoid collision with the
    ``SourceAttribution`` dataclass in ``provenance/source_linker.py``.
    """

    model_config = ConfigDict(extra="allow")

    claim: str
    source_sentence: str
    source_title: str
    source_chunk_id: str
    similarity_score: float


# ─── 11 top-level sub-models (each carries latency_ms + seed) ────────


class ShapleyPayload(BaseModel):
    """Typed Shapley attributor payload (Monte-Carlo Shapley values)."""

    model_config = ConfigDict(extra="allow")

    chunks: list[ShapleyChunk]
    value_empty: float
    value_full: float
    efficiency_residual: float
    max_standard_error: float
    sample_count: int
    seed: int
    latency_ms: float


class IntegratedEvidencePayload(BaseModel):
    """Typed Aumann-Shapley integrated-evidence attributor payload."""

    model_config = ConfigDict(extra="allow")

    chunks: list[IntegratedEvidenceChunk]
    target_distance: float
    completeness_residual: float
    step_count: int
    seed: None = None
    latency_ms: float


class NnlsPayload(BaseModel):
    """Typed non-negative least-squares decomposer payload."""

    model_config = ConfigDict(extra="allow")

    chunks: list[NnlsChunk]
    residual_norm: float
    seed: None = None
    latency_ms: float


class TokenOcclusionPayload(BaseModel):
    """Typed per-answer-token occlusion attributor payload."""

    model_config = ConfigDict(extra="allow")

    tokens: list[TokenOcclusionToken]
    base_similarity: float
    grounding_threshold: float
    token_count: int
    seed: None = None
    latency_ms: float


class ParaphraseStabilityPayload(BaseModel):
    """Typed paraphrase-based retrieval stability payload."""

    model_config = ConfigDict(extra="allow")

    paraphrases: list[ParaphraseResult]
    retrieval_stability_score: float
    mean_jaccard: float
    mean_kendall_tau: float
    paraphrase_count: int
    seed: int
    latency_ms: float


class SymptomImportancePayload(BaseModel):
    """Typed symptom-importance payload (per-symptom weights)."""

    model_config = ConfigDict(extra="allow")

    weights: dict[str, float]
    latency_ms: float
    seed: None = None


class ContrastiveAlignmentPayload(BaseModel):
    """Typed contrastive-alignment payload (H1 vs H2 per-symptom)."""

    model_config = ConfigDict(extra="allow")

    items: list[ContrastiveItem]
    latency_ms: float
    seed: None = None


class EvidenceConsensusPayload(BaseModel):
    """Typed evidence-consensus payload (retrieval agreement summary)."""

    model_config = ConfigDict(extra="allow")

    score: float
    status: str
    latency_ms: float
    seed: None = None


class PerturbationPayload(BaseModel):
    """Typed perturbation attributor payload (ghost-passage detector)."""

    model_config = ConfigDict(extra="allow")

    attributions: list[PerturbationAttribution]
    ghost_count: int
    latency_ms: float
    seed: None = None


class SourceAttributionPayload(BaseModel):
    """Typed source-attribution payload (claim-to-source linkage)."""

    model_config = ConfigDict(extra="allow")

    attributions: list[SourceAttributionItem]
    coverage_score: float
    latency_ms: float
    seed: None = None


class CounterfactualRetrievalPayload(BaseModel):
    """Typed counterfactual-retrieval payload (memorization detector)."""

    model_config = ConfigDict(extra="allow")

    memorization_flag: str
    conclusion_similarity: float
    is_context_dependent: bool
    confidence: float
    latency_ms: float
    seed: None = None


# ─── Aggregate: the exact 11-key payload ────────────────────────────


class ExplainabilityPayload(BaseModel):
    """Typed 11-key explainability response envelope.

    Aggregates the eleven attributor payloads into the single
    top-level ``explainability`` key of ``DiagnoseResponse``. Keys
    match ``provenance._registry.ATTRIBUTOR_NAMES`` exactly and in
    order (Req 9.3, 9.4).

    During the strangler migration the aggregate uses
    ``ConfigDict(extra="allow")`` to absorb any transitional keys
    emitted by the pre-refactor suite; the lock-down to
    ``extra="forbid"`` (Req 9.7) ships in a later migration step once
    every attributor's output is confirmed exact.
    """

    model_config = ConfigDict(extra="allow")

    shapley: ShapleyPayload
    integrated_evidence: IntegratedEvidencePayload
    nnls_decomposition: NnlsPayload
    token_occlusion: TokenOcclusionPayload
    paraphrase_stability: ParaphraseStabilityPayload
    symptom_importance: SymptomImportancePayload
    contrastive_alignment: ContrastiveAlignmentPayload
    evidence_consensus: EvidenceConsensusPayload
    perturbation: PerturbationPayload
    source_attribution: SourceAttributionPayload
    counterfactual_retrieval: CounterfactualRetrievalPayload
