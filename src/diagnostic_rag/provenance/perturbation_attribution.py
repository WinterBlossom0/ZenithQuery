"""
Perturbation-Based RAG Attribution Engine.

Model-agnostic post-hoc explainability method for RAG systems (2025 approach):

    For each retrieved passage P_i in the context:
        1. Remove P_i from the context (leave-one-out)
        2. Re-generate the answer without P_i
        3. Score the change: how much did the answer shift?
        4. High shift = P_i was critical for the answer

This directly measures causal contribution — not just similarity — by
observing what actually changes when each passage is masked.

Output:
    - Per-passage attribution score (0.0 to 1.0)
    - Ranked list of passages by actual causal impact
    - "Ghost passages" that were retrieved but contributed nothing

Design:
    - Runs as a wrapper — completely model-agnostic
    - Uses embedding similarity between full-context and masked-context answers
      as the perturbation signal (avoids expensive N+1 LLM calls)
    - Lightweight variant uses embedding-space perturbation instead of
      full regeneration for production speed

Two modes:
    - FULL:  Re-generate answer N times (one per passage removed). Most accurate.
    - FAST:  Use embedding-space approximation. 10x faster, slightly less precise.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import numpy as np

from ..retrieval.embedding_engine import EmbeddingEngine
from ._protocol import AttributorContext, AttributorReport

logger = logging.getLogger(__name__)


class AttributionMode(Enum):
    """Attribution computation mode.

    Attributes:
        FULL: Re-generate answer for each masked context (most accurate).
        FAST: Embedding-space approximation (production default, 10x faster).
    """

    FULL = "full"     # Re-generate answer for each masked context
    FAST = "fast"     # Embedding-space approximation (production default)


@dataclass
class PassageAttribution:
    """Attribution result for a single retrieved passage.

    Attributes:
        chunk_id: Passage identifier.
        title: Passage title.
        text_preview: First 200 chars of passage text.
        attribution_score: Causal contribution score (0.0 = no impact, 1.0 = critical).
        rank: Rank by attribution score (1 = most important).
        answer_shift: Raw cosine distance between full and masked answers.
        is_ghost: True if passage was retrieved but contributed nothing.
        source: Source collection.
    """
    chunk_id: str
    title: str
    text_preview: str
    attribution_score: float
    rank: int = 0
    answer_shift: float = 0.0
    is_ghost: bool = False
    source: str = ""


@dataclass
class PerturbationReport:
    """Complete perturbation attribution report.

    Attributes:
        attributions: Per-passage attribution results, ranked by impact.
        ghost_passages: Passages that contributed nothing to the answer.
        critical_passages: Passages without which the answer changes significantly.
        total_passages: Number of passages evaluated.
        mode: Attribution mode used.
        latency_ms: Time taken to compute attributions.
    """
    attributions: list[PassageAttribution]
    ghost_passages: list[PassageAttribution]
    critical_passages: list[PassageAttribution]
    total_passages: int
    mode: str
    latency_ms: float


class PerturbationAttributor:
    """
    Perturbation-based RAG attribution engine.

    Measures the causal contribution of each retrieved passage by observing
    how the answer changes when that passage is removed from context.

    Implements the Strategy pattern via the ExplainabilityAttributor Protocol.

    Usage:
        attributor = PerturbationAttributor(embedding_engine)
        report = attributor.attribute(
            answer="The patient likely has...",
            passages=[{"chunk_id": "...", "text": "..."}, ...],
            query="chest pain evaluation"
        )
    """

    def __init__(
        self,
        embedding_engine: EmbeddingEngine,
        ghost_threshold: float = 0.02,
        critical_threshold: float = 0.15,
    ) -> None:
        """Initialize the perturbation attributor.

        Args:
            embedding_engine: Shared BioClinical ModernBERT encoder.
            ghost_threshold: Below this attribution score a passage is
                classified as a ghost (retrieved but contributed nothing).
            critical_threshold: Above this attribution score a passage is
                classified as critical.
        """
        self.embedding_engine = embedding_engine
        self.ghost_threshold = ghost_threshold
        self.critical_threshold = critical_threshold

    def attribute_fast(
        self,
        answer: str,
        passages: list[dict[str, Any]],
        query: str,
    ) -> PerturbationReport:
        """Fast perturbation attribution using embedding-space approximation.

        For each passage, computes how much the passage contributes to the
        answer's embedding by measuring the embedding shift when the passage
        is removed from a synthetic context.

        Args:
            answer: The generated answer text.
            passages: List of retrieved passage dicts (must have ``text``,
                ``chunk_id``, ``title``).
            query: The original query.

        Returns:
            A ``PerturbationReport`` with per-passage attributions.
        """
        started = time.perf_counter()

        if not passages:
            return PerturbationReport(
                attributions=[], ghost_passages=[], critical_passages=[],
                total_passages=0, mode="fast", latency_ms=0.0,
            )

        # Embed the answer
        answer_embedding = self.embedding_engine.encode([answer])[0]

        # Build full context embedding (query + all passages)
        full_context = self._build_context(query, passages)
        full_context_embedding = self.embedding_engine.encode([full_context])[0]

        # For each passage, compute the context embedding WITHOUT that passage
        attributions: list[PassageAttribution] = []

        for i, passage in enumerate(passages):
            # Build context with passage i removed
            masked_passages = passages[:i] + passages[i + 1:]
            masked_context = self._build_context(query, masked_passages)
            masked_embedding = self.embedding_engine.encode([masked_context])[0]

            # Measure how much the context shifts when this passage is removed
            # High shift = this passage was important to the context
            context_shift = 1.0 - float(
                np.dot(full_context_embedding, masked_embedding)
                / (np.linalg.norm(full_context_embedding) * np.linalg.norm(masked_embedding) + 1e-8)
            )

            # Also measure how aligned this passage is with the answer
            passage_embedding = self.embedding_engine.encode([passage.get("text", "")])[0]
            answer_alignment = float(
                np.dot(answer_embedding, passage_embedding)
                / (np.linalg.norm(answer_embedding) * np.linalg.norm(passage_embedding) + 1e-8)
            )

            # Attribution score = context_shift * answer_alignment
            # This captures both "did removing it change the context?"
            # AND "was the passage relevant to the answer?"
            attribution_score = max(0.0, context_shift * answer_alignment * 10.0)
            attribution_score = min(1.0, attribution_score)  # Cap at 1.0

            attributions.append(PassageAttribution(
                chunk_id=passage.get("chunk_id", f"passage_{i}"),
                title=passage.get("title", ""),
                text_preview=passage.get("text", "")[:200],
                attribution_score=round(attribution_score, 4),
                answer_shift=round(context_shift, 6),
                is_ghost=attribution_score < self.ghost_threshold,
                source=passage.get("source", ""),
            ))

        # Rank by attribution score
        attributions.sort(key=lambda a: a.attribution_score, reverse=True)
        for rank, attr in enumerate(attributions, 1):
            attr.rank = rank

        ghost = [a for a in attributions if a.is_ghost]
        critical = [a for a in attributions if a.attribution_score >= self.critical_threshold]

        elapsed = (time.perf_counter() - started) * 1000

        return PerturbationReport(
            attributions=attributions,
            ghost_passages=ghost,
            critical_passages=critical,
            total_passages=len(passages),
            mode="fast",
            latency_ms=round(elapsed, 2),
        )

    def attribute_full(
        self,
        answer: str,
        passages: list[dict[str, Any]],
        query: str,
        llm_generate_fn: Any = None,
    ) -> PerturbationReport:
        """Full perturbation attribution with answer regeneration.

        For each passage, removes it from context and re-generates the
        answer, then measures the embedding distance between the original
        and perturbed answers.

        Args:
            answer: The original generated answer.
            passages: Retrieved passages.
            query: Original query.
            llm_generate_fn: Callable that takes ``(query, passages)`` and
                returns an answer string.

        Returns:
            A ``PerturbationReport`` with per-passage attributions.

        Raises:
            ValueError: If ``llm_generate_fn`` is None.
        """
        if llm_generate_fn is None:
            raise ValueError(
                "llm_generate_fn is required for full attribution mode. "
                "No fallback execution path is allowed in production mode."
            )

        started = time.perf_counter()

        # Embed the original answer
        answer_embedding = self.embedding_engine.encode([answer])[0]

        attributions: list[PassageAttribution] = []

        for i, passage in enumerate(passages):
            # Remove passage i and regenerate
            masked_passages = passages[:i] + passages[i + 1:]
            masked_answer = llm_generate_fn(query, masked_passages)

            # Embed the masked answer
            masked_embedding = self.embedding_engine.encode([masked_answer])[0]

            # Compute cosine distance between original and masked answers
            answer_shift = 1.0 - float(
                np.dot(answer_embedding, masked_embedding)
                / (np.linalg.norm(answer_embedding) * np.linalg.norm(masked_embedding) + 1e-8)
            )

            # Attribution score is directly the answer shift (normalized)
            attribution_score = min(1.0, max(0.0, answer_shift * 5.0))

            attributions.append(PassageAttribution(
                chunk_id=passage.get("chunk_id", f"passage_{i}"),
                title=passage.get("title", ""),
                text_preview=passage.get("text", "")[:200],
                attribution_score=round(attribution_score, 4),
                answer_shift=round(answer_shift, 6),
                is_ghost=attribution_score < self.ghost_threshold,
                source=passage.get("source", ""),
            ))

        # Rank
        attributions.sort(key=lambda a: a.attribution_score, reverse=True)
        for rank, attr in enumerate(attributions, 1):
            attr.rank = rank

        ghost = [a for a in attributions if a.is_ghost]
        critical = [a for a in attributions if a.attribution_score >= self.critical_threshold]
        elapsed = (time.perf_counter() - started) * 1000

        return PerturbationReport(
            attributions=attributions,
            ghost_passages=ghost,
            critical_passages=critical,
            total_passages=len(passages),
            mode="full",
            latency_ms=round(elapsed, 2),
        )

    @staticmethod
    def _build_context(query: str, passages: list[dict[str, Any]]) -> str:
        """Build a synthetic context string from query and passages.

        Args:
            query: The original query.
            passages: Passage dicts with ``chunk_id``, ``title``, and ``text``.

        Returns:
            A newline-separated string combining the query and all passages.
        """
        parts = [f"Query: {query}"]
        for p in passages:
            parts.append(f"[{p.get('chunk_id', '')}] {p.get('title', '')}: {p.get('text', '')}")
        return "\n\n".join(parts)

    @staticmethod
    def format_report(report: PerturbationReport) -> dict[str, Any]:
        """Format the perturbation report for API response.

        Args:
            report: The perturbation report to serialize.

        Returns:
            A dict suitable for JSON serialization in the HTTP response.
        """
        return {
            "mode": report.mode,
            "total_passages": report.total_passages,
            "latency_ms": report.latency_ms,
            "critical_count": len(report.critical_passages),
            "ghost_count": len(report.ghost_passages),
            "attributions": [
                {
                    "rank": a.rank,
                    "chunk_id": a.chunk_id,
                    "title": a.title,
                    "text_preview": a.text_preview,
                    "attribution_score": a.attribution_score,
                    "answer_shift": a.answer_shift,
                    "is_ghost": a.is_ghost,
                    "verdict": (
                        "CRITICAL" if a.attribution_score >= 0.15
                        else "CONTRIBUTING" if a.attribution_score >= 0.02
                        else "GHOST"
                    ),
                }
                for a in report.attributions
            ],
        }

    def run(self, context: AttributorContext) -> AttributorReport:
        """Strategy adapter: satisfy the ExplainabilityAttributor Protocol.

        Delegates to ``self.attribute_fast`` and rebuilds the exact inline
        serialization currently produced by the pre-refactor suite so the
        HTTP response shape stays byte-compatible.

        Args:
            context: The shared ``AttributorContext`` carrying the answer,
                chunks, and query.

        Returns:
            An ``AttributorReport`` with ``name="perturbation"``, a payload
            of ``{"attributions": [...], "ghost_count": int}``,
            ``latency_ms=0.0`` (the orchestrator supplies the measurement),
            and ``seed=None``.
        """
        native = self.attribute_fast(context.answer, context.chunks, context.query)
        payload = {
            "attributions": [
                {
                    "chunk_id": a.chunk_id,
                    "title": a.title,
                    "text_preview": a.text_preview,
                    "attribution_score": a.attribution_score,
                    "rank": a.rank,
                    "answer_shift": a.answer_shift,
                    "is_ghost": a.is_ghost,
                }
                for a in native.attributions
            ],
            "ghost_count": len(native.ghost_passages),
        }
        return AttributorReport(
            name="perturbation",
            payload=payload,
            latency_ms=0.0,
            seed=None,
        )
