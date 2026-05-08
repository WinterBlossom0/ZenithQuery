"""
Retrieval Confidence Gap Display.

Shows the cosine similarity gap between the top-1 and top-5 retrieved passages.

Interpretation:
    - WIDE gap  (>0.15): Strong signal — top passage clearly dominates, high confidence
    - NARROW gap (<0.05): Multiple competing guidelines exist, treat with caution
    - MODERATE gap (0.05-0.15): Reasonable confidence, but alternatives worth reviewing

This metric directly exposes retrieval ambiguity to the diagnostic reasoning layer
and the clinician. When the gap is narrow, the system should:
    1. Surface ALL top passages as equally plausible
    2. Flag the ambiguity in the answer
    3. Recommend human review of competing guidelines
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass
class ConfidenceGapResult:
    """Retrieval confidence gap analysis result.

    Attributes:
        top_1_score: Cosine similarity of the highest-ranked passage.
        top_5_score: Cosine similarity of the 5th-ranked passage (or last if <5).
        gap: Absolute difference between top_1 and top_5.
        gap_ratio: Relative gap (gap / top_1). Higher = more confident.
        interpretation: Human-readable interpretation of the gap.
        confidence_level: "high", "moderate", or "low".
        competing_guidelines: True if gap suggests multiple plausible guidelines.
        all_scores: Full list of retrieval scores for display.
    """
    top_1_score: float
    top_5_score: float
    gap: float
    gap_ratio: float
    interpretation: str
    confidence_level: str
    competing_guidelines: bool
    all_scores: list[float]


def compute_confidence_gap(
    retrieval_results: list[dict[str, Any]],
    score_key: str = "score",
) -> ConfidenceGapResult:
    """
    Compute the retrieval confidence gap from search results.

    Args:
        retrieval_results: List of retrieval result dicts, each containing
                          a score field (cosine similarity or relevance score).
        score_key: Key name for the score field in each result dict.

    Returns:
        ConfidenceGapResult with gap analysis and interpretation.
    """
    if not retrieval_results:
        return ConfidenceGapResult(
            top_1_score=0.0,
            top_5_score=0.0,
            gap=0.0,
            gap_ratio=0.0,
            interpretation="No retrieval results available.",
            confidence_level="low",
            competing_guidelines=False,
            all_scores=[],
        )

    # Extract and sort scores (descending)
    scores = sorted(
        [float(r.get(score_key, 0.0)) for r in retrieval_results],
        reverse=True,
    )

    top_1 = scores[0] if scores else 0.0
    top_5_idx = min(4, len(scores) - 1)  # 0-indexed: position 4 = 5th result
    top_5 = scores[top_5_idx] if scores else 0.0

    gap = abs(top_1 - top_5)
    gap_ratio = gap / max(top_1, 1e-8)

    # Interpret the gap
    if gap > 0.15:
        interpretation = (
            f"HIGH CONFIDENCE: Top passage (score={top_1:.4f}) clearly dominates. "
            f"Gap of {gap:.4f} to rank-5 (score={top_5:.4f}) indicates strong "
            f"agreement on the primary evidence source."
        )
        confidence_level = "high"
        competing = False
    elif gap > 0.05:
        interpretation = (
            f"MODERATE CONFIDENCE: Top passage (score={top_1:.4f}) leads, but "
            f"rank-5 (score={top_5:.4f}) is within striking distance (gap={gap:.4f}). "
            f"Consider reviewing alternative evidence sources."
        )
        confidence_level = "moderate"
        competing = False
    else:
        interpretation = (
            f"LOW CONFIDENCE — COMPETING GUIDELINES DETECTED: Top passage "
            f"(score={top_1:.4f}) and rank-5 (score={top_5:.4f}) are nearly "
            f"identical (gap={gap:.4f}). Multiple plausible evidence sources exist. "
            f"Treat all top results as equally relevant — human review recommended."
        )
        confidence_level = "low"
        competing = True

    return ConfidenceGapResult(
        top_1_score=round(top_1, 6),
        top_5_score=round(top_5, 6),
        gap=round(gap, 6),
        gap_ratio=round(gap_ratio, 6),
        interpretation=interpretation,
        confidence_level=confidence_level,
        competing_guidelines=competing,
        all_scores=[round(s, 6) for s in scores[:10]],  # Top 10 for display
    )


def format_confidence_gap(result: ConfidenceGapResult) -> dict[str, Any]:
    """Format a confidence gap result for API response serialization.

    Args:
        result: Computed ConfidenceGapResult instance.

    Returns:
        Dict with top_1_score, top_5_score, gap, gap_ratio,
        confidence_level, competing_guidelines, interpretation,
        and score_distribution fields.
    """
    return {
        "top_1_score": result.top_1_score,
        "top_5_score": result.top_5_score,
        "gap": result.gap,
        "gap_ratio": result.gap_ratio,
        "confidence_level": result.confidence_level,
        "competing_guidelines": result.competing_guidelines,
        "interpretation": result.interpretation,
        "score_distribution": result.all_scores,
    }
