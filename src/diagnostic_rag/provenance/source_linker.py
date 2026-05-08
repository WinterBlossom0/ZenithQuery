"""
Provenance Source Linker — Exact source attribution for answer verification.

Every answer displays:
    - The exact source sentence from the retrieved document
    - The original guideline context (surrounding paragraph)
    - Side-by-side proof: claim → source → context

This module ensures that no answer is generated without traceable evidence.
The system PROVES its reasoning instead of guessing it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..core.text_ops import split_sentences
from ..retrieval.embedding_engine import EmbeddingEngine
from ._protocol import AttributorContext, AttributorReport


@dataclass
class SourceAttribution:
    """A single source attribution linking an answer claim to evidence.

    Attributes:
        claim: The specific claim from the generated answer.
        source_sentence: The exact sentence from the source document.
        source_context: Surrounding paragraph from the source document.
        source_title: Title of the source document.
        source_chunk_id: Chunk identifier.
        similarity_score: Semantic similarity between claim and source.
        guideline_reference: Original guideline reference if available.
    """
    claim: str
    source_sentence: str
    source_context: str
    source_title: str
    source_chunk_id: str
    similarity_score: float
    guideline_reference: str = ""


@dataclass
class ProvenanceReport:
    """Complete provenance report for a generated answer.

    Attributes:
        answer: The full generated answer.
        attributions: Per-claim source attributions.
        unattributed_claims: Claims without strong source support.
        coverage_score: Fraction of answer claims with source attribution.
        verification_status: 'fully_verified', 'partially_verified', or 'unverified'.
    """
    answer: str
    attributions: list[SourceAttribution]
    unattributed_claims: list[str]
    coverage_score: float
    verification_status: str


class SourceLinker:
    """
    Links answer claims to exact source sentences and guideline context.

    For each sentence in the generated answer, finds the closest matching
    sentence in the retrieved source documents and extracts the surrounding
    context to prove the reasoning chain.

    Implements the Strategy pattern via the ExplainabilityAttributor Protocol.

    Attributes:
        embedding_engine: Shared BioClinical ModernBERT encoder.
        similarity_threshold: Minimum similarity to consider a match.
    """

    def __init__(
        self,
        embedding_engine: EmbeddingEngine,
        similarity_threshold: float = 0.4,
    ) -> None:
        """Initialize the source linker.

        Args:
            embedding_engine: Shared embedding engine for similarity scoring.
            similarity_threshold: Minimum cosine similarity for a claim to be
                considered attributed. Lower values produce more attributions
                but less precision.
        """
        self.embedding_engine = embedding_engine
        self.similarity_threshold = similarity_threshold

    def attribute(
        self,
        answer: str,
        source_documents: list[dict[str, Any]],
    ) -> ProvenanceReport:
        """Generate a full provenance report for an answer.

        Splits the answer into claims (sentences), then finds the best
        matching source sentence for each claim.

        Args:
            answer: The generated answer text.
            source_documents: Retrieved document chunks used for generation.

        Returns:
            A ``ProvenanceReport`` with per-claim attributions, unattributed
            claims, coverage score, and verification status.
        """
        # Split answer into claims (sentences)
        claims = self._split_into_claims(answer)
        if not claims:
            return ProvenanceReport(
                answer=answer,
                attributions=[],
                unattributed_claims=[],
                coverage_score=0.0,
                verification_status="unverified",
            )

        # Build source sentence index
        source_sentences = self._extract_source_sentences(source_documents)
        if not source_sentences:
            return ProvenanceReport(
                answer=answer,
                attributions=[],
                unattributed_claims=claims,
                coverage_score=0.0,
                verification_status="unverified",
            )

        # Embed all claims and source sentences
        claim_embeddings = self.embedding_engine.encode(claims)
        sentence_texts = [s["sentence"] for s in source_sentences]
        source_embeddings = self.embedding_engine.encode(sentence_texts)

        # Find best match for each claim
        attributions: list[SourceAttribution] = []
        unattributed: list[str] = []

        similarity_matrix = claim_embeddings @ source_embeddings.T

        for claim_idx, claim in enumerate(claims):
            similarities = similarity_matrix[claim_idx]
            best_idx = int(np.argmax(similarities))
            best_score = float(similarities[best_idx])

            if best_score >= self.similarity_threshold:
                source = source_sentences[best_idx]
                attributions.append(SourceAttribution(
                    claim=claim,
                    source_sentence=source["sentence"],
                    source_context=source["context"],
                    source_title=source["title"],
                    source_chunk_id=source["chunk_id"],
                    similarity_score=round(best_score, 4),
                    guideline_reference=source.get("guideline_ref", ""),
                ))
            else:
                unattributed.append(claim)

        # Calculate coverage
        total = len(claims)
        attributed = len(attributions)
        coverage = attributed / total if total > 0 else 0.0

        if coverage >= 0.8:
            status = "fully_verified"
        elif coverage >= 0.4:
            status = "partially_verified"
        else:
            status = "unverified"

        return ProvenanceReport(
            answer=answer,
            attributions=attributions,
            unattributed_claims=unattributed,
            coverage_score=round(coverage, 4),
            verification_status=status,
        )

    def format_side_by_side(
        self,
        report: ProvenanceReport,
    ) -> list[dict[str, str]]:
        """Format attributions as side-by-side claim-to-source pairs.

        Args:
            report: Provenance report from ``attribute()``.

        Returns:
            A list of dicts with keys ``claim``, ``source_sentence``,
            ``source_context``, ``source_title``, ``chunk_id``, and
            ``similarity``.
        """
        pairs = []
        for attr in report.attributions:
            pairs.append({
                "claim": attr.claim,
                "source_sentence": attr.source_sentence,
                "source_context": attr.source_context,
                "source_title": attr.source_title,
                "chunk_id": attr.source_chunk_id,
                "similarity": attr.similarity_score,
            })
        return pairs

    def _split_into_claims(self, text: str) -> list[str]:
        """Split answer text into individual claims (sentences)."""
        sentences = split_sentences(text.strip())
        # Filter out very short or trivial sentences
        claims = [
            s.strip() for s in sentences
            if len(s.strip()) > 15 and not s.strip().startswith("Note:")
        ]
        return claims

    def _extract_source_sentences(
        self, documents: list[dict[str, Any]]
    ) -> list[dict[str, str]]:
        """
        Extract individual sentences from source documents with context.

        For each sentence, preserves the surrounding paragraph as context
        for provenance display.
        """
        source_sentences = []

        for doc in documents:
            text = doc.get("text", "")
            title = doc.get("title", "")
            chunk_id = doc.get("chunk_id", "")

            sentences = split_sentences(text)

            for i, sentence in enumerate(sentences):
                sentence = sentence.strip()
                if len(sentence) < 20:
                    continue

                # Build context: 1 sentence before + current + 1 sentence after
                context_parts = []
                if i > 0:
                    context_parts.append(sentences[i - 1].strip())
                context_parts.append(sentence)
                if i < len(sentences) - 1:
                    context_parts.append(sentences[i + 1].strip())
                context = " ".join(context_parts)

                source_sentences.append({
                    "sentence": sentence,
                    "context": context,
                    "title": title,
                    "chunk_id": chunk_id,
                    "guideline_ref": doc.get("source", ""),
                })

        return source_sentences

    def run(self, context: AttributorContext) -> AttributorReport:
        """Strategy adapter: satisfy the ExplainabilityAttributor Protocol.

        Delegates to ``self.attribute`` and rebuilds the exact inline
        serialization currently produced by the pre-refactor suite so the
        HTTP response shape stays byte-compatible.

        Args:
            context: The shared ``AttributorContext`` carrying the answer
                and chunks.

        Returns:
            An ``AttributorReport`` with ``name="source_attribution"``, a
            payload of ``{"attributions": [...], "coverage_score": float}``,
            ``latency_ms=0.0`` (the orchestrator supplies the
            measurement), and ``seed=None``.
        """
        native = self.attribute(context.answer, context.chunks)
        payload = {
            "attributions": [
                {
                    "claim": a.claim,
                    "source_sentence": a.source_sentence,
                    "source_title": a.source_title,
                    "source_chunk_id": a.source_chunk_id,
                    "similarity_score": a.similarity_score,
                }
                for a in native.attributions
            ],
            "coverage_score": native.coverage_score,
        }
        return AttributorReport(
            name="source_attribution",
            payload=payload,
            latency_ms=0.0,
            seed=None,
        )
