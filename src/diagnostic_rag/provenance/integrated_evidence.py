"""
Integrated-Evidence Path Attribution (Aumann–Shapley path integration).

Implements a discrete path-integration approach that interpolates evidence
inclusion from empty context to full context in ``step_count`` steps and
computes per-chunk marginal answer-embedding shifts projected onto the
unit direction vector from empty to full.

The projected path contribution formula guarantees exact completeness
(sum of contributions = target_distance) within float32 accumulation
error (1e-4 tolerance).
"""

from __future__ import annotations

import logging
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from ..retrieval.embedding_engine import EmbeddingEngine
from ._protocol import AttributorContext, AttributorReport
from ._suite_common import _safe_encode, _timed, build_context_repr

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class PathChunkResult:
    """Per-chunk path attribution result.

    Attributes:
        chunk_id: Passage identifier.
        title: Passage title.
        entry_step: The discrete step at which this chunk enters the path.
        path_contribution: Projected marginal contribution along the unit
            direction vector.
        cumulative_contribution: Running sum of path contributions up to
            and including this chunk.
    """

    chunk_id: str
    title: str
    entry_step: int
    path_contribution: float
    cumulative_contribution: float


@dataclass(frozen=True)
class IntegratedEvidenceReport:
    """Full integrated-evidence attribution report.

    Attributes:
        chunks: Per-chunk path attribution results in ranked order.
        target_distance: L2 distance between empty and full context embeddings.
        completeness_residual: Absolute difference between the sum of path
            contributions and the target distance.
        step_count: Number of discrete integration steps used.
        seed: Always None (deterministic attributor).
        latency_ms: Wall-clock computation time in milliseconds.
    """

    chunks: list[PathChunkResult]
    target_distance: float
    completeness_residual: float
    step_count: int
    seed: None
    latency_ms: float


class IntegratedEvidenceAttributor:
    """Aumann–Shapley path attributor over retrieved chunks.

    Uses the shared EmbeddingEngine to compute answer-embedding trajectories
    across a discrete evidence-inclusion path, projecting marginal shifts
    onto the unit direction from empty to full context.

    Implements the Strategy pattern via the ExplainabilityAttributor Protocol.
    """

    def __init__(self, embedding_engine: EmbeddingEngine) -> None:
        """Initialize with the shared embedding engine.

        Args:
            embedding_engine: The shared EmbeddingEngine instance.
        """
        self._engine = embedding_engine

    def attribute(
        self,
        answer: str,
        chunks: list[dict[str, Any]],
        *,
        step_count: int = 32,
    ) -> IntegratedEvidenceReport:
        """Compute path attribution for each chunk via Aumann–Shapley integration.

        Args:
            answer: The generated answer text.
            chunks: List of chunk dicts with at least 'chunk_id', 'title',
                'text', and optionally 'score'/'discriminative_score' keys.
            step_count: Number of discrete steps along the inclusion path.

        Returns:
            An IntegratedEvidenceReport with per-chunk path contributions,
            cumulative contributions, and completeness diagnostics.

        Raises:
            ValueError: If no chunks are provided.
        """
        if len(chunks) == 0:
            raise ValueError(
                "Integrated_Evidence_Attributor requires at least 1 chunk"
            )

        try:
            partial_report, latency_ms = _timed(
                lambda: self._compute(answer, chunks, step_count)
            )
        except Exception as exc:
            logger.error(
                "explainability.integrated_evidence failed: %s",
                type(exc).__name__,
            )
            raise

        # Construct final report with measured latency
        report = IntegratedEvidenceReport(
            chunks=partial_report.chunks,
            target_distance=partial_report.target_distance,
            completeness_residual=partial_report.completeness_residual,
            step_count=partial_report.step_count,
            seed=None,
            latency_ms=latency_ms,
        )

        logger.info(
            "explainability.integrated_evidence ok chunks=%d latency_ms=%.2f",
            len(chunks),
            latency_ms,
        )

        return report

    def _compute(
        self,
        answer: str,
        chunks: list[dict[str, Any]],
        step_count: int,
    ) -> IntegratedEvidenceReport:
        """Core path-integration computation logic."""
        n = len(chunks)

        # Step 1: Sort chunks by descending score (stable sort)
        scored_chunks = sorted(
            enumerate(chunks),
            key=lambda ic: ic[1].get(
                "score", ic[1].get("discriminative_score", 0.0)
            ),
            reverse=True,
        )
        # scored_chunks is a list of (original_index, chunk_dict) in ranked order

        # Step 2: Build cumulative subsets S_k of size round(k * n / step_count)
        # for k = 0..step_count
        subset_sizes = [
            round(k * n / step_count) for k in range(step_count + 1)
        ]

        # Step 3: Compute embeddings e_k for each step
        embeddings: list[np.ndarray] = []
        for k in range(step_count + 1):
            size_k = subset_sizes[k]
            subset_chunks = [
                scored_chunks[i][1] for i in range(size_k)
            ]
            context_text = build_context_repr(subset_chunks)
            e_k = _safe_encode(self._engine, context_text)
            embeddings.append(e_k)

        # Step 4: Compute unit direction vector u = (e_full - e_empty) / ||e_full - e_empty||
        e_empty = embeddings[0]
        e_full = embeddings[step_count]
        diff = e_full - e_empty
        target_distance = float(np.linalg.norm(diff))

        if target_distance < 1e-12:
            # Degenerate case: empty and full embeddings are identical
            u = np.zeros_like(diff)
        else:
            u = diff / target_distance

        # Step 5: For each chunk entering at step k, compute path_contribution
        # Determine which step each chunk enters (first step where it's included)
        # A chunk at ranked position j enters at the first k where subset_sizes[k] > j
        entry_steps: list[int] = []  # entry_step for each ranked position
        for j in range(n):
            # Find the first k where subset_sizes[k] > j
            entry_k = step_count  # default to last step
            for k in range(step_count + 1):
                if subset_sizes[k] > j:
                    entry_k = k
                    break
            entry_steps.append(entry_k)

        # Compute the projected shift at each step k (for k=1..step_count)
        step_projected_shifts: list[float] = []
        for k in range(1, step_count + 1):
            shift = embeddings[k] - embeddings[k - 1]
            projected = float(np.dot(shift, u))
            step_projected_shifts.append(projected)

        # For each step k, count how many chunks enter at that step
        chunks_entering_at_step: dict[int, list[int]] = {}
        for j in range(n):
            k = entry_steps[j]
            if k not in chunks_entering_at_step:
                chunks_entering_at_step[k] = []
            chunks_entering_at_step[k].append(j)

        # Assign path_contribution to each chunk
        path_contributions = np.zeros(n, dtype=np.float64)
        for k in range(1, step_count + 1):
            if k in chunks_entering_at_step:
                entering = chunks_entering_at_step[k]
                count = len(entering)
                projected_shift = step_projected_shifts[k - 1]
                contribution_per_chunk = projected_shift / count
                for j in entering:
                    path_contributions[j] = contribution_per_chunk

        # Step 6: Compute cumulative_contribution as running sum along ranked order
        cumulative_contributions = np.cumsum(path_contributions)

        # Step 7 & 8: target_distance already computed; completeness_residual
        completeness_residual = float(
            abs(path_contributions.sum() - target_distance)
        )

        # Build results in ranked order (same order as sorted chunks)
        chunk_results: list[PathChunkResult] = []
        for j in range(n):
            orig_idx, chunk_dict = scored_chunks[j]
            chunk_results.append(
                PathChunkResult(
                    chunk_id=chunk_dict.get("chunk_id", ""),
                    title=chunk_dict.get("title", ""),
                    entry_step=entry_steps[j],
                    path_contribution=float(path_contributions[j]),
                    cumulative_contribution=float(cumulative_contributions[j]),
                )
            )

        return IntegratedEvidenceReport(
            chunks=chunk_results,
            target_distance=target_distance,
            completeness_residual=completeness_residual,
            step_count=step_count,
            seed=None,
            latency_ms=0.0,  # Overwritten by caller with actual timing
        )

    def run(self, context: AttributorContext) -> AttributorReport:
        """Strategy adapter: satisfy the ExplainabilityAttributor Protocol.

        Delegates to ``self.attribute`` and serializes the
        ``IntegratedEvidenceReport`` into the ``integrated_evidence``
        payload dict expected by the HTTP response.

        Args:
            context: The shared ``AttributorContext`` carrying the answer
                and chunks.

        Returns:
            An ``AttributorReport`` with ``name="integrated_evidence"``,
            the serialized report as ``payload``, the native
            ``latency_ms``, and ``seed=None`` (the attributor is
            deterministic).

        Raises:
            ValueError: Propagated from ``self.attribute`` when no
                chunks are provided.
        """
        native = self.attribute(
            answer=context.answer,
            chunks=context.chunks,
            step_count=32,
        )
        return AttributorReport(
            name="integrated_evidence",
            payload=asdict(native),
            latency_ms=native.latency_ms,
            seed=None,
        )
