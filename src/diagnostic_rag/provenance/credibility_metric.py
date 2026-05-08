"""Credibility Metric — Cross-quartile answer divergence scoring.

Measures how credible the primary answer is by generating alternate
answers from progressively worse evidence quartiles and comparing
medical term overlap.

Algorithm:
    1. Split K chunks into 4 quartiles of K/4 each.
    2. Generate Answer 1 from Q1 (already done — this is the main answer).
    3. Generate Answer 2 from Q2, Answer 3 from Q3, Answer 4 from Q4.
    4. Extract medical terms from Answer 1 (constant across all comparisons).
    5. Compute grounding scores:
       - g1 = jaccard(Answer 1 terms, top K/8 chunk terms) — original grounding
       - g2 = jaccard(Answer 1 terms, Answer 2 terms)
       - g3 = jaccard(Answer 1 terms, Answer 3 terms)
       - g4 = jaccard(Answer 1 terms, Answer 4 terms)
    6. xscore = (|g1-g2| + |g1-g3| + |g1-g4|) / (g1+g2+g3+g4)

Interpretation:
    - High xscore → Answer 1 is uniquely grounded in top evidence,
      alternate answers diverge → CREDIBLE.
    - Low xscore → All answers say the same thing regardless of
      evidence quality → likely memorized, NOT CREDIBLE.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

from ..inference.llm_engine import LLMEngine
from .grounding_metric import GroundingMetric

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class CredibilityResult:
    """Result of the credibility metric computation.

    Attributes:
        xscore: Final credibility score (0.0 to 1.0+). Higher = more credible.
        g1: Grounding of Answer 1 against top K/8 chunks.
        g2: Jaccard of Answer 1 terms vs Answer 2 terms.
        g3: Jaccard of Answer 1 terms vs Answer 3 terms.
        g4: Jaccard of Answer 1 terms vs Answer 4 terms.
        answer2_preview: First 100 chars of Answer 2.
        answer3_preview: First 100 chars of Answer 3.
        answer4_preview: First 100 chars of Answer 4.
    """

    xscore: float
    g1: float
    g2: float
    g3: float
    g4: float
    answer2_preview: str
    answer3_preview: str
    answer4_preview: str


class CredibilityMetric:
    """Cross-quartile credibility scorer.

    Generates alternate answers from progressively worse evidence
    quartiles and measures how much the primary answer diverges from
    them. High divergence = credible (answer is genuinely grounded
    in top evidence). Low divergence = suspicious (model says the
    same thing regardless of evidence quality).

    Attributes:
        _llm: Shared LLMEngine for alternate answer generation + term extraction.
        _grounding: Shared GroundingMetric for g1 computation.
    """

    def __init__(self, llm_engine: LLMEngine) -> None:
        """Initialize with the shared LLM engine.

        Args:
            llm_engine: The shared LLMEngine for generation and extraction.
        """
        self._llm = llm_engine
        self._grounding = GroundingMetric(llm_engine)

    def compute(
        self,
        query: str,
        answer1: str,
        chunks: list[dict[str, Any]],
        top_k: int,
        patient_context: dict[str, Any] | None = None,
    ) -> CredibilityResult:
        """Compute the credibility score.

        Args:
            query: The original patient query.
            answer1: The primary answer (generated from top K/4 chunks).
            chunks: All K retrieved chunks ordered by relevance.
            top_k: Retrieval depth K.
            patient_context: Patient demographics for alternate generation.

        Returns:
            A ``CredibilityResult`` with xscore and component g-values.

        Raises:
            RuntimeError: If any LLM call fails.
        """
        # Split chunks into 4 quartiles
        q_size = max(1, top_k // 4)
        q1 = chunks[:q_size]
        q2 = chunks[q_size:q_size * 2]
        q3 = chunks[q_size * 2:q_size * 3]
        q4 = chunks[q_size * 3:q_size * 4]

        # g1: original grounding (Answer 1 vs top K/8 chunks)
        g1_result = self._grounding.compute(answer1, chunks, top_k)
        g1 = g1_result.score

        # Generate alternate answers from Q2, Q3, Q4
        answer2 = self._generate_from_quartile(query, q2, patient_context)
        answer3 = self._generate_from_quartile(query, q3, patient_context)
        answer4 = self._generate_from_quartile(query, q4, patient_context)

        # Extract terms from Answer 1 (constant reference)
        answer1_terms = self._grounding._extract_terms(answer1)

        # Extract terms from alternate answers
        answer2_terms = self._grounding._extract_terms(answer2)
        answer3_terms = self._grounding._extract_terms(answer3)
        answer4_terms = self._grounding._extract_terms(answer4)

        # g2, g3, g4: jaccard(Answer 1 terms, Answer N terms)
        g2 = self._grounding._jaccard(answer1_terms, answer2_terms)
        g3 = self._grounding._jaccard(answer1_terms, answer3_terms)
        g4 = self._grounding._jaccard(answer1_terms, answer4_terms)

        # xscore = (|g1-g2| + |g1-g3| + |g1-g4|) / (g1+g2+g3+g4)
        numerator = abs(g1 - g2) + abs(g1 - g3) + abs(g1 - g4)
        denominator = g1 + g2 + g3 + g4
        xscore = numerator / denominator if denominator > 0 else 0.0

        return CredibilityResult(
            xscore=round(xscore, 4),
            g1=round(g1, 4),
            g2=round(g2, 4),
            g3=round(g3, 4),
            g4=round(g4, 4),
            answer2_preview=answer2[:100],
            answer3_preview=answer3[:100],
            answer4_preview=answer4[:100],
        )

    def _generate_from_quartile(
        self,
        query: str,
        quartile_chunks: list[dict[str, Any]],
        patient_context: dict[str, Any] | None = None,
    ) -> str:
        """Generate an answer using only the given quartile's chunks.

        Args:
            query: Patient query.
            quartile_chunks: The subset of chunks to use as evidence.
            patient_context: Patient demographics.

        Returns:
            The generated answer string.

        Raises:
            RuntimeError: If the LLM fails to produce an answer.
        """
        evidence_text = "\n".join(
            f"[{i+1}] {c.get('title', '')}: {c.get('text', '')[:300]}"
            for i, c in enumerate(quartile_chunks[:5])  # Cap at 5 chunks
        )

        ctx_block = ""
        if patient_context:
            parts = []
            if patient_context.get("age"):
                parts.append(f"Age: {patient_context['age']}")
            if patient_context.get("sex"):
                parts.append(f"Sex: {patient_context['sex']}")
            if patient_context.get("symptoms"):
                parts.append(f"Symptoms: {', '.join(patient_context['symptoms'])}")
            if parts:
                ctx_block = "\nPatient: " + ", ".join(parts)

        prompt = (
            f"<|im_start|>system\n"
            f"You are ZenithQuery, a diagnostic reasoning engine. "
            f"Answer based ONLY on the provided evidence.{ctx_block}\n"
            f"<|im_end|>\n"
            f"<|im_start|>user\n"
            f"Evidence:\n{evidence_text}\n\n"
            f"Question: {query}\n\n"
            f"Provide a concise diagnostic assessment based on the evidence above.\n"
            f"<|im_end|>\n"
            f"<|im_start|>assistant\n"
        )

        result = self._llm.generate_from_prompt(prompt, max_tokens=settings.max_tokens)
        pkv = result.get("past_key_values")
        if pkv is not None:
            self._llm.compress_kv_cache(pkv)
        return result["answer"]
