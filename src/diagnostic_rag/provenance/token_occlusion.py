"""
Token Occlusion Attribution (per-answer-token grounding via occlude-and-re-embed).

Implements counterfactual answer-token occlusion: for each token in the
generated answer, replaces it with a mask/pad token, re-embeds the occluded
answer, and measures the drop in cosine similarity to the retrieved context.

Tokens whose removal causes a large similarity drop are well-grounded in the
retrieved evidence; tokens whose removal has little effect may come from the
model's parametric memory rather than the context.
"""

from __future__ import annotations

import logging
from dataclasses import asdict, dataclass
from typing import Any, ClassVar

import numpy as np

from ..inference.llm_engine import LLMEngine
from ..retrieval.embedding_engine import EmbeddingEngine
from ._protocol import AttributorContext, AttributorReport
from ._suite_common import _safe_encode, _timed, build_context_repr

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class TokenOcclusionResult:
    """Per-token occlusion attribution result.

    Attributes:
        position: Zero-based token position in the answer.
        token_text: Decoded text of the token.
        grounding_score: Drop in cosine similarity when this token is masked.
        is_grounded: True if ``grounding_score`` exceeds the threshold.
    """

    position: int
    token_text: str
    grounding_score: float
    is_grounded: bool


@dataclass(frozen=True)
class TokenOcclusionReport:
    """Full token occlusion attribution report.

    Attributes:
        tokens: Per-token grounding results.
        base_similarity: Cosine similarity between the original answer
            embedding and the context embedding.
        grounding_threshold: Minimum grounding score for a token to be
            considered grounded.
        token_count: Total number of tokens in the answer.
        seed: Always None (deterministic attributor).
        latency_ms: Wall-clock computation time in milliseconds.
    """

    tokens: list[TokenOcclusionResult]
    base_similarity: float
    grounding_threshold: float
    token_count: int
    seed: None
    latency_ms: float


class TokenOcclusionAttributor:
    """Per-answer-token grounding attributor via single-token occlusion.

    Uses the shared LLMEngine tokenizer to tokenize the answer and the
    shared EmbeddingEngine to compute cosine similarities between occluded
    answer variants and the retrieved context.

    Implements the Strategy pattern via the ExplainabilityAttributor Protocol.
    """

    MAX_TOKENS: ClassVar[int] = 1024

    def __init__(
        self,
        embedding_engine: EmbeddingEngine,
        llm_engine: LLMEngine,
    ) -> None:
        """Initialize with shared engines.

        Args:
            embedding_engine: The shared EmbeddingEngine instance.
            llm_engine: The shared LLMEngine instance (provides tokenizer).
        """
        self._engine = embedding_engine
        self._llm_engine = llm_engine

    def attribute(
        self,
        answer: str,
        chunks: list[dict[str, Any]],
        *,
        grounding_threshold: float = 0.005,
    ) -> TokenOcclusionReport:
        """Compute per-token grounding scores via occlusion.

        Args:
            answer: The generated answer text.
            chunks: List of chunk dicts with at least a 'text' key.
            grounding_threshold: Minimum grounding_score for a token to be
                considered grounded. Default 0.005.

        Returns:
            A TokenOcclusionReport with per-token grounding scores.

        Raises:
            ValueError: If the answer has fewer than 3 tokens, more than
                1024 tokens, or chunks is empty.
        """
        if not chunks:
            raise ValueError(
                "Token_Occlusion_Attributor requires at least 1 chunk"
            )

        tokenizer = self._llm_engine.tokenizer
        token_ids = tokenizer.encode(answer, add_special_tokens=False)

        if len(token_ids) < 3:
            raise ValueError(
                "Token_Occlusion_Attributor requires an answer with at least 3 tokens"
            )

        if len(token_ids) > self.MAX_TOKENS:
            raise ValueError(
                f"Token_Occlusion_Attributor: answer has {len(token_ids)} tokens, "
                f"exceeds max_tokens={self.MAX_TOKENS}"
            )

        try:
            partial_report, latency_ms = _timed(
                lambda: self._compute(
                    answer, chunks, token_ids, tokenizer, grounding_threshold
                )
            )
        except Exception as exc:
            logger.error(
                "explainability.token_occlusion failed: %s",
                type(exc).__name__,
            )
            raise

        report = TokenOcclusionReport(
            tokens=partial_report.tokens,
            base_similarity=partial_report.base_similarity,
            grounding_threshold=partial_report.grounding_threshold,
            token_count=partial_report.token_count,
            seed=None,
            latency_ms=latency_ms,
        )

        logger.info(
            "explainability.token_occlusion ok tokens=%d chunks=%d latency_ms=%.2f",
            len(token_ids),
            len(chunks),
            latency_ms,
        )

        return report

    def _compute(
        self,
        answer: str,
        chunks: list[dict[str, Any]],
        token_ids: list[int],
        tokenizer: Any,
        grounding_threshold: float,
    ) -> TokenOcclusionReport:
        """Core token occlusion computation logic."""
        n_tokens = len(token_ids)

        # Build context representation and embed it
        context = build_context_repr(chunks)
        e_context = _safe_encode(self._engine, context)

        # Embed the original answer
        e_answer = _safe_encode(self._engine, answer)

        # Base similarity (both unit-norm → cosine)
        base_similarity = float(np.dot(e_answer, e_context))

        # Determine mask token id
        mask_id = tokenizer.mask_token_id
        if mask_id is None:
            mask_id = tokenizer.pad_token_id

        # Build all occluded text variants for batched encoding
        occluded_texts: list[str] = []
        for i in range(n_tokens):
            occluded_ids = list(token_ids)
            occluded_ids[i] = mask_id
            occluded_text = tokenizer.decode(occluded_ids, skip_special_tokens=False)
            occluded_texts.append(occluded_text)

        # Batch encode all occluded variants in a single call for throughput
        occluded_embeddings = self._engine.encode_documents(occluded_texts)
        # Shape: (n_tokens, dim), already L2-normalized

        # Compute per-token grounding scores
        token_results: list[TokenOcclusionResult] = []
        for i in range(n_tokens):
            e_occluded = occluded_embeddings[i]
            occluded_similarity = float(np.dot(e_occluded, e_context))
            grounding_score = base_similarity - occluded_similarity
            is_grounded = grounding_score > grounding_threshold
            token_text = tokenizer.decode(
                [token_ids[i]], skip_special_tokens=False
            )

            token_results.append(
                TokenOcclusionResult(
                    position=i,
                    token_text=token_text,
                    grounding_score=grounding_score,
                    is_grounded=is_grounded,
                )
            )

        return TokenOcclusionReport(
            tokens=token_results,
            base_similarity=base_similarity,
            grounding_threshold=grounding_threshold,
            token_count=n_tokens,
            seed=None,
            latency_ms=0.0,  # Overwritten by caller with actual timing
        )

    def run(self, context: AttributorContext) -> AttributorReport:
        """Strategy adapter: satisfy the ExplainabilityAttributor Protocol.

        Delegates to ``self.attribute`` and serializes the
        ``TokenOcclusionReport`` into the ``token_occlusion`` payload
        dict expected by the HTTP response.

        Args:
            context: The shared ``AttributorContext`` carrying the answer
                and chunks.

        Returns:
            An ``AttributorReport`` with ``name="token_occlusion"``, the
            serialized report as ``payload``, the native ``latency_ms``,
            and ``seed=None``.

        Raises:
            ValueError: Propagated from ``self.attribute`` when the answer
                has fewer than 3 tokens, more than 1024 tokens, or no
                chunks are provided.
        """
        native = self.attribute(
            answer=context.answer,
            chunks=context.chunks,
            grounding_threshold=0.005,
        )
        return AttributorReport(
            name="token_occlusion",
            payload=asdict(native),
            latency_ms=native.latency_ms,
            seed=None,
        )
