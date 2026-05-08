"""
NNLS Answer-Embedding Decomposition.

Solves a non-negative least-squares projection of the answer embedding onto
the basis formed by retrieved-chunk embeddings, yielding a unique additive
decomposition that identifies which chunks actually span the answer's
semantic direction.

Uses ``scipy.optimize.nnls`` to minimize ``||E_chunks^T @ w - e_answer||_2``
subject to ``w >= 0``, where ``E_chunks`` is the matrix of L2-normalized
chunk embeddings and ``e_answer`` is the L2-normalized answer embedding.
"""

from __future__ import annotations

import logging
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from scipy.optimize import nnls

from ..retrieval.embedding_engine import EmbeddingEngine
from ._protocol import AttributorContext, AttributorReport
from ._suite_common import _safe_encode, _timed

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class NnlsChunkWeight:
    """Per-chunk NNLS weight result.

    Attributes:
        chunk_id: Passage identifier.
        title: Passage title.
        weight: Raw NNLS weight (non-negative).
        normalized_weight: Weight divided by the sum of all weights.
    """

    chunk_id: str
    title: str
    weight: float
    normalized_weight: float


@dataclass(frozen=True)
class NnlsReport:
    """Full NNLS decomposition report.

    Attributes:
        chunks: Per-chunk weight results.
        residual_norm: L2 norm of the NNLS residual vector.
        seed: Always None (deterministic attributor).
        latency_ms: Wall-clock computation time in milliseconds.
    """

    chunks: list[NnlsChunkWeight]
    residual_norm: float
    seed: None
    latency_ms: float


class NnlsDecomposer:
    """Non-negative least-squares decomposer over retrieved chunks.

    Projects the answer embedding onto the chunk-embedding basis via
    ``scipy.optimize.nnls``, producing per-chunk weights that indicate
    which chunks span the answer's semantic direction in the non-negative
    cone.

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
    ) -> NnlsReport:
        """Compute NNLS decomposition of the answer embedding over chunk embeddings.

        Args:
            answer: The generated answer text.
            chunks: List of chunk dicts with at least 'chunk_id', 'title',
                and 'text' keys.

        Returns:
            An NnlsReport with per-chunk weights, normalized weights,
            and the residual norm.

        Raises:
            ValueError: If no chunks are provided.
            RuntimeError: If the answer embedding is orthogonal to all
                chunk embeddings in the non-negative cone (all weights zero).
        """
        if len(chunks) == 0:
            raise ValueError("NNLS_Decomposer requires at least 1 chunk")

        try:
            partial_report, latency_ms = _timed(
                lambda: self._compute(answer, chunks)
            )
        except Exception as exc:
            logger.error(
                "explainability.nnls_decomposition failed: %s",
                type(exc).__name__,
            )
            raise

        # Construct final report with measured latency
        report = NnlsReport(
            chunks=partial_report.chunks,
            residual_norm=partial_report.residual_norm,
            seed=None,
            latency_ms=latency_ms,
        )

        logger.info(
            "explainability.nnls_decomposition ok chunks=%d residual_norm=%.6f seed=None latency_ms=%.2f",
            len(chunks),
            report.residual_norm,
            latency_ms,
        )

        return report

    def _compute(
        self,
        answer: str,
        chunks: list[dict[str, Any]],
    ) -> NnlsReport:
        """Core NNLS computation logic."""
        # Step 1: Encode the answer — already L2-normalized by the encoder
        e_answer = _safe_encode(self._engine, answer)

        # Step 2: Build chunk texts
        chunk_texts = [f"{c['title']}\n{c['text']}" for c in chunks]

        # Step 3: Encode all chunks — shape (n, dim), already L2-normalized
        E = self._engine.encode_documents(chunk_texts)

        # Step 4: Solve NNLS: minimize ||E.T @ w - e_answer||_2 s.t. w >= 0
        # E.T has shape (dim, n)
        w, residual = nnls(E.T, e_answer)

        # Step 5: Residual norm from scipy's second return value
        residual_norm = float(residual)

        # Step 6: Check if all weights are zero
        weight_sum = w.sum()
        if weight_sum == 0:
            raise RuntimeError(
                "NNLS_Decomposer: answer embedding is orthogonal to all "
                "chunk embeddings in the non-negative cone"
            )

        # Step 7: Compute normalized weights
        normalized_weights = w / weight_sum

        # Build per-chunk results
        chunk_results: list[NnlsChunkWeight] = []
        for i, chunk in enumerate(chunks):
            chunk_results.append(
                NnlsChunkWeight(
                    chunk_id=chunk.get("chunk_id", ""),
                    title=chunk.get("title", ""),
                    weight=float(w[i]),
                    normalized_weight=float(normalized_weights[i]),
                )
            )

        return NnlsReport(
            chunks=chunk_results,
            residual_norm=residual_norm,
            seed=None,
            latency_ms=0.0,  # Overwritten by caller with actual timing
        )

    def run(self, context: AttributorContext) -> AttributorReport:
        """Strategy adapter: satisfy the ExplainabilityAttributor Protocol.

        Delegates to ``self.attribute`` and serializes the ``NnlsReport``
        into the ``nnls_decomposition`` payload dict expected by the HTTP
        response.

        Args:
            context: The shared ``AttributorContext`` carrying the answer
                and chunks.

        Returns:
            An ``AttributorReport`` with ``name="nnls_decomposition"``,
            the serialized report as ``payload``, the native
            ``latency_ms``, and ``seed=None``.

        Raises:
            ValueError: Propagated from ``self.attribute`` when no chunks
                are provided.
            RuntimeError: Propagated from ``self.attribute`` when the
                answer embedding is orthogonal to every chunk in the
                non-negative cone.
        """
        native = self.attribute(
            answer=context.answer,
            chunks=context.chunks,
        )
        return AttributorReport(
            name="nnls_decomposition",
            payload=asdict(native),
            latency_ms=native.latency_ms,
            seed=None,
        )
