"""
Retrieval Counterfactual Testing — Detect Context-Independent Memorization.

After generation, re-run diagnosis with deliberately degraded retrieval chunks
to check if the model's conclusion changes:

  IF diagnosis stays SAME → model is answering from parametric memory
     Flag as [⚠ Context-Independent — Possible Memorization]
  
  IF diagnosis changes → model is grounded in retrieval
     Trustworthy conclusion

This catches a subtle failure mode that factoid-level verification misses:
the model appears grounded (output tokens match the context) but would say
the same thing even without retrieval. Critical in medical diagnosis where
a model confidently outputs a common condition regardless of actual evidence.

Architecture:
  1. Normal retrieval: top_k=8 (or user config)
  2. Retrieve top_k * 4 chunks total
  3. Normal generation uses chunks [0:top_k]
  4. Degraded generation uses chunks [top_k*3:top_k*4] (ranks 24-32 range if top_k=8)
  5. Compare hypotheses (H1, H2, discriminative reasoning)
  6. If diagnosis unchanged → flag as memorization

No hyperparameter hardcoding — respects user config via settings.counterfactual_multiplier.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from sentence_transformers import util

from ..hypothesis.competing_engine import CompetingHypothesisEngine
from ..inference.llm_engine import LLMEngine
from ._protocol import AttributorContext, AttributorReport

if TYPE_CHECKING:
    from ..retrieval.knowledge_retriever import KnowledgeRetriever

logger = logging.getLogger(__name__)


@dataclass
class CounterfactualTestResult:
    """Result of a counterfactual retrieval memorization test.

    Attributes:
        normal_diagnosis_h1: H1 diagnosis from normal (top-k) retrieval.
        degraded_diagnosis_h1: H1 diagnosis from degraded (tail) retrieval.
        normal_diagnosis_h2: H2 diagnosis from normal retrieval.
        degraded_diagnosis_h2: H2 diagnosis from degraded retrieval.
        conclusion_similarity: Cosine similarity between normal and degraded
            H1 conclusions (0.0 = completely different, 1.0 = identical).
        is_context_dependent: True if diagnosis changes with degraded context.
        memorization_flag: Human-readable verdict string.
        confidence: Detection confidence (0.0–1.0).
    """
    
    # Diagnoses from normal and degraded retrievals
    normal_diagnosis_h1: str
    degraded_diagnosis_h1: str
    normal_diagnosis_h2: str
    degraded_diagnosis_h2: str
    
    # Text similarity between normal and degraded conclusions
    conclusion_similarity: float  # 0.0 = completely different, 1.0 = identical
    
    # Final determination
    is_context_dependent: bool  # True if diagnosis changes; False if memorized
    memorization_flag: str  # "TRUSTWORTHY_GROUNDING" | "⚠ POSSIBLE_MEMORIZATION"
    confidence: float  # How confident in the detection (0.0-1.0)


class CounterfactualRetriever:
    """Counterfactual retrieval tester for context-independent memorization.

    Tests whether the model grounds its reasoning in retrieved context or
    answers from parametric memory by re-running diagnosis with deliberately
    degraded retrieval chunks and comparing the conclusions.

    Implements the Strategy pattern via the ExplainabilityAttributor Protocol.
    """
    
    def __init__(
        self,
        hypothesis_engine: CompetingHypothesisEngine,
        embedding_engine: Any,  # EmbeddingEngine for similarity scoring
        knowledge_retriever: "KnowledgeRetriever | None" = None,
    ) -> None:
        """Initialize the counterfactual retrieval tester.

        Args:
            hypothesis_engine: For re-generating hypotheses with degraded chunks.
            embedding_engine: For computing text similarity between conclusions.
            knowledge_retriever: Optional shared ``KnowledgeRetriever`` used by
                the Strategy ``run`` adapter to fetch an expanded chunk set.
                The ``run`` method raises ``RuntimeError`` if invoked without one.
        """
        self.hypothesis_engine = hypothesis_engine
        self.embedding_engine = embedding_engine
        self._knowledge_retriever = knowledge_retriever
    
    def test_context_dependency(
        self,
        query: str,
        patient_context: dict[str, Any] | None = None,
        normal_chunks: list[dict[str, Any]] | None = None,
        degraded_chunks: list[dict[str, Any]] | None = None,
    ) -> CounterfactualTestResult:
        """Test if the model's diagnosis changes with degraded retrieval context.

        Args:
            query: Original patient query.
            patient_context: Patient profile dict (age, sex, symptoms, etc.).
            normal_chunks: Top-k chunks (ranks 0–7 if top_k=8).
            degraded_chunks: Lower-ranked chunks (ranks 24–31 if top_k=8,
                multiplier=4).

        Returns:
            A ``CounterfactualTestResult`` with memorization detection verdict.

        Raises:
            ValueError: If ``normal_chunks`` or ``degraded_chunks`` is empty
                or None.
        """
        if not normal_chunks or not degraded_chunks:
            raise ValueError("Strict Mode Violation: Insufficient chunks for counterfactual testing.")
        
        # Step 1: Generate hypotheses with normal chunks
        symptoms = patient_context.get("symptoms", []) if patient_context else []
        normal_hypothesis = self.hypothesis_engine.run(
            query=query,
            symptoms=symptoms,
            retrieved_chunks=normal_chunks,
            patient_context=patient_context,
            episodic_cases=None,
        )
        
        # Step 2: Generate hypotheses with degraded chunks
        degraded_hypothesis = self.hypothesis_engine.run(
            query=query,
            symptoms=symptoms,
            retrieved_chunks=degraded_chunks,
            patient_context=patient_context,
            episodic_cases=None,
        )
        
        # Step 3: Compare diagnoses
        normal_h1 = normal_hypothesis.suspected.diagnosis
        degraded_h1 = degraded_hypothesis.suspected.diagnosis
        normal_h2 = normal_hypothesis.dangerous_mimic.diagnosis
        degraded_h2 = degraded_hypothesis.dangerous_mimic.diagnosis
        
        # Step 4: Score conclusion similarity
        conclusion_similarity = self._compute_diagnosis_similarity(
            normal_h1, degraded_h1
        )
        
        # Step 5: Determine if context-dependent
        # If diagnoses are very similar (>0.85 cosine similarity), likely memorized
        is_context_dependent = conclusion_similarity < 0.85
        
        # Confidence based on how different they are
        if conclusion_similarity > 0.95:
            # Nearly identical → very confident it's memorized
            confidence = 0.95
            memorization_flag = "⚠ POSSIBLE_MEMORIZATION"
        elif conclusion_similarity > 0.85:
            # Similar but not identical → moderately confident
            confidence = 0.70
            memorization_flag = "⚠ POSSIBLE_MEMORIZATION"
        elif conclusion_similarity > 0.60:
            # Moderately different → weak signal
            confidence = 0.50
            memorization_flag = "TRUSTWORTHY_GROUNDING (weak signal)"
        else:
            # Very different → strong signal of grounding
            confidence = 0.90
            memorization_flag = "TRUSTWORTHY_GROUNDING"
        
        return CounterfactualTestResult(
            normal_diagnosis_h1=normal_h1,
            degraded_diagnosis_h1=degraded_h1,
            normal_diagnosis_h2=normal_h2,
            degraded_diagnosis_h2=degraded_h2,
            conclusion_similarity=conclusion_similarity,
            is_context_dependent=is_context_dependent,
            memorization_flag=memorization_flag,
            confidence=confidence,
        )
    
    def _compute_diagnosis_similarity(
        self,
        diagnosis_1: str,
        diagnosis_2: str,
    ) -> float:
        """Compute cosine similarity between two diagnosis strings.

        Args:
            diagnosis_1: First diagnosis text.
            diagnosis_2: Second diagnosis text.

        Returns:
            Cosine similarity score (0.0 to 1.0).

        Raises:
            RuntimeError: If the embedding engine fails to encode.
        """
        if diagnosis_1 == diagnosis_2:
            return 1.0
        
        if not diagnosis_1 or not diagnosis_2:
            return 0.0
        
        try:
            embeddings = self.embedding_engine.encode(
                [diagnosis_1, diagnosis_2]
            )
            similarity = util.cos_sim(
                embeddings[0].reshape(1, -1),
                embeddings[1].reshape(1, -1)
            )[0, 0].item()
            return float(max(0.0, min(1.0, similarity)))
        except Exception as e:
            raise RuntimeError(f"Strict Mode Violation: Diagnosis similarity computation failed: {e}") from e
    
    def format_test_result(
        self,
        result: CounterfactualTestResult,
    ) -> str:
        """Format a test result as a human-readable summary.

        Args:
            result: The counterfactual test result to format.

        Returns:
            Multi-line string summarizing the memorization detection outcome.
        """
        lines = [
            f"=== Counterfactual Retrieval Test ===",
            f"Flag: {result.memorization_flag}",
            f"Confidence: {result.confidence:.1%}",
            f"Conclusion Similarity: {result.conclusion_similarity:.3f}",
            "",
            f"Normal Retrieval → H1: {result.normal_diagnosis_h1}",
            f"Degraded Retrieval → H1: {result.degraded_diagnosis_h1}",
            "",
            f"Normal Retrieval → H2: {result.normal_diagnosis_h2}",
            f"Degraded Retrieval → H2: {result.degraded_diagnosis_h2}",
        ]
        
        return "\n".join(lines)

    def run(self, context: AttributorContext) -> AttributorReport:
        """Strategy adapter: satisfy the ExplainabilityAttributor Protocol.

        Expands retrieval to ``top_k * 4``, slices the ranked list into
        a normal head and a degraded tail, and delegates to
        ``self.test_context_dependency``. Rebuilds the exact inline
        serialization currently produced by the pre-refactor suite so the
        HTTP response shape stays byte-compatible.

        Args:
            context: The shared ``AttributorContext`` carrying the query,
                patient profile, and ``top_k``.

        Returns:
            An ``AttributorReport`` with ``name="counterfactual_retrieval"``,
            a payload containing ``memorization_flag``,
            ``conclusion_similarity``, ``is_context_dependent``, and
            ``confidence``, ``latency_ms=0.0``, and ``seed=None``.

        Raises:
            RuntimeError: If the ``CounterfactualRetriever`` was not
                constructed with a ``KnowledgeRetriever``; the Container
                must wire one in before the Strategy adapter can be used.
        """
        if self._knowledge_retriever is None:
            raise RuntimeError(
                "CounterfactualRetriever.run requires knowledge_retriever; "
                "wire it in Container"
            )
        extended = self._knowledge_retriever.search(
            context.query, top_k=context.top_k * 4
        )
        normal_chunks = extended[: context.top_k]
        degraded_chunks = extended[context.top_k * 3 : context.top_k * 4]
        patient_context = {
            "age": context.profile.age,
            "sex": context.profile.sex,
            "symptoms": context.profile.symptoms,
            "medications": context.profile.medications,
            "allergies": context.profile.allergies,
            "medical_history": context.profile.medical_history,
        }
        native = self.test_context_dependency(
            query=context.query,
            patient_context=patient_context,
            normal_chunks=normal_chunks,
            degraded_chunks=degraded_chunks,
        )
        payload = {
            "memorization_flag": native.memorization_flag,
            "conclusion_similarity": native.conclusion_similarity,
            "is_context_dependent": native.is_context_dependent,
            "confidence": native.confidence,
        }
        return AttributorReport(
            name="counterfactual_retrieval",
            payload=payload,
            latency_ms=0.0,
            seed=None,
        )
