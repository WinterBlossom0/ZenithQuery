"""
Shapley Chunk Attribution (Kernel-SHAP over retrieved chunks).

Implements Monte-Carlo ApproShapley estimation of Shapley values over the
set of retrieved chunks, using the negated L2 distance between the answer
embedding produced from a chunk subset and the answer embedding produced
from the full-context set as the value function.

Positive Shapley values indicate the chunk pushes the synthesized answer
toward the full-context answer; negative values indicate it pushes away.
"""

from __future__ import annotations

import logging
from dataclasses import asdict, dataclass
from math import sqrt
from typing import Any

import numpy as np

from ..retrieval.embedding_engine import EmbeddingEngine
from ._protocol import AttributorContext, AttributorReport
from ._suite_common import _safe_encode, _timed, build_context_repr

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ShapleyChunkResult:
    """Per-chunk Shapley attribution result.

    Attributes:
        chunk_id: Passage identifier.
        title: Passage title.
        shapley_value: Estimated Shapley value (positive = pushes toward
            full-context answer).
        standard_error: Standard error of the Shapley estimate.
        rank: Rank by descending absolute Shapley value (1 = most important).
    """

    chunk_id: str
    title: str
    shapley_value: float
    standard_error: float
    rank: int


@dataclass(frozen=True)
class ShapleyReport:
    """Full Shapley attribution report.

    Attributes:
        chunks: Per-chunk results sorted by descending absolute Shapley value.
        value_empty: Value function evaluated on the empty set.
        value_full: Value function evaluated on the full chunk set.
        efficiency_residual: Absolute difference between the sum of Shapley
            values and ``value_full - value_empty``.
        max_standard_error: Maximum standard error across all chunks.
        sample_count: Number of random permutations sampled.
        seed: RNG seed used for reproducibility.
        latency_ms: Wall-clock computation time in milliseconds.
    """

    chunks: list[ShapleyChunkResult]
    value_empty: float
    value_full: float
    efficiency_residual: float
    max_standard_error: float
    sample_count: int
    seed: int
    latency_ms: float


class ShapleyAttributor:
    """Monte-Carlo Kernel-SHAP attributor over retrieved chunks.

    Uses the shared EmbeddingEngine to compute value functions based on
    negated L2 distance between subset context embeddings and the full
    answer embedding.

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
        sample_count: int = 128,
        seed: int = 0,
    ) -> ShapleyReport:
        """Compute Shapley values for each chunk via ApproShapley.

        Args:
            answer: The generated answer text.
            chunks: List of chunk dicts with at least 'chunk_id', 'title',
                and 'text' keys.
            sample_count: Number of random permutations to sample.
            seed: RNG seed for reproducibility.

        Returns:
            A ShapleyReport with per-chunk Shapley values, standard errors,
            and efficiency diagnostics.

        Raises:
            ValueError: If fewer than 2 chunks are provided.
        """
        if len(chunks) < 2:
            raise ValueError("Shapley_Attributor requires at least 2 chunks")

        try:
            partial_report, latency_ms = _timed(
                lambda: self._compute(answer, chunks, sample_count, seed)
            )
        except Exception as exc:
            logger.error(
                "explainability.shapley failed: %s", type(exc).__name__
            )
            raise

        # Construct final report with measured latency
        report = ShapleyReport(
            chunks=partial_report.chunks,
            value_empty=partial_report.value_empty,
            value_full=partial_report.value_full,
            efficiency_residual=partial_report.efficiency_residual,
            max_standard_error=partial_report.max_standard_error,
            sample_count=partial_report.sample_count,
            seed=partial_report.seed,
            latency_ms=latency_ms,
        )

        logger.info(
            "explainability.shapley ok chunks=%d latency_ms=%.2f",
            len(chunks),
            latency_ms,
        )

        return report

    def _compute(
        self,
        answer: str,
        chunks: list[dict[str, Any]],
        sample_count: int,
        seed: int,
    ) -> ShapleyReport:
        """Core Shapley computation logic."""
        n = len(chunks)

        # Embed the full answer once
        e_answer = _safe_encode(self._engine, answer)

        # Cache: frozenset of indices -> embedding of T(subset)
        embed_cache: dict[frozenset[int], np.ndarray] = {}

        def _get_embedding(indices: frozenset[int]) -> np.ndarray:
            if indices in embed_cache:
                return embed_cache[indices]
            subset_chunks = [chunks[i] for i in sorted(indices)]
            context_text = build_context_repr(subset_chunks)
            emb = _safe_encode(self._engine, context_text)
            embed_cache[indices] = emb
            return emb

        def _value(indices: frozenset[int]) -> float:
            """v(S) = -||e(T(S)) - e(answer)||_2"""
            e_subset = _get_embedding(indices)
            return -float(np.linalg.norm(e_subset - e_answer))

        # Compute value_full and value_empty
        all_indices = frozenset(range(n))
        empty_indices = frozenset()

        value_full = _value(all_indices)
        value_empty = _value(empty_indices)

        # Accumulate marginal contributions per chunk
        # marginals[j] collects all marginal contributions for chunk j
        marginals: list[list[float]] = [[] for _ in range(n)]

        rng = np.random.default_rng(seed)

        for _ in range(sample_count):
            perm = rng.permutation(n)
            s_prev = frozenset()
            v_prev = _value(s_prev)

            for j in perm:
                s_next = s_prev | {int(j)}
                v_next = _value(s_next)
                marginal = v_next - v_prev
                marginals[int(j)].append(marginal)
                s_prev = s_next
                v_prev = v_next

        # Compute Shapley values and standard errors
        phi = np.zeros(n, dtype=np.float64)
        se = np.zeros(n, dtype=np.float64)

        for j in range(n):
            m_arr = np.array(marginals[j], dtype=np.float64)
            phi[j] = m_arr.mean()
            se[j] = m_arr.std(ddof=0) / sqrt(sample_count)

        # Efficiency residual
        efficiency_residual = float(abs(phi.sum() - (value_full - value_empty)))
        max_standard_error = float(se.max())

        # Sort by descending |shapley_value| and assign ranks
        abs_phi = np.abs(phi)
        sorted_indices = np.argsort(-abs_phi)

        chunk_results: list[ShapleyChunkResult] = []
        for rank_idx, chunk_idx in enumerate(sorted_indices):
            chunk_results.append(
                ShapleyChunkResult(
                    chunk_id=chunks[chunk_idx].get("chunk_id", ""),
                    title=chunks[chunk_idx].get("title", ""),
                    shapley_value=float(phi[chunk_idx]),
                    standard_error=float(se[chunk_idx]),
                    rank=rank_idx + 1,
                )
            )

        return ShapleyReport(
            chunks=chunk_results,
            value_empty=float(value_empty),
            value_full=float(value_full),
            efficiency_residual=efficiency_residual,
            max_standard_error=max_standard_error,
            sample_count=sample_count,
            seed=seed,
            latency_ms=0.0,  # Overwritten by caller with actual timing
        )

    def run(self, context: AttributorContext) -> AttributorReport:
        """Strategy adapter: satisfy the ExplainabilityAttributor Protocol.

        Delegates to ``self.attribute`` and serializes the ``ShapleyReport``
        into the ``shapley`` payload dict expected by the HTTP response.

        Args:
            context: The shared ``AttributorContext`` carrying the answer,
                chunks, and RNG seed.

        Returns:
            An ``AttributorReport`` with ``name="shapley"``, the serialized
            ``ShapleyReport`` as ``payload``, the native ``latency_ms``, and
            ``seed=context.seed``.

        Raises:
            ValueError: Propagated from ``self.attribute`` when fewer than
                2 chunks are provided.
        """
        native = self.attribute(
            answer=context.answer,
            chunks=context.chunks,
            sample_count=128,
            seed=context.seed,
        )
        return AttributorReport(
            name="shapley",
            payload=asdict(native),
            latency_ms=native.latency_ms,
            seed=context.seed,
        )
