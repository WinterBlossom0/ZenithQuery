"""
Factoid-Level Verification with Tiered Confidence Scoring.

Instead of binary [grounded|ungrounded], decompose each diagnostic sentence
into atomic subject-predicate-object triples (factoids), verify each independently,
and assign 3-tier confidence:
  - GROUNDED: cosine_sim >= 0.72 (high confidence, well supported)
  - PARTIALLY_GROUNDED: 0.50 <= cosine_sim < 0.72 (some basis, weak evidence)
  - UNGROUNDED: cosine_sim < 0.50 (little/no support in retrieved context)

This catches nuanced failures where a model is "kind of" supported but not strongly.
In medical context, clinician seeing [Partially Grounded] knows to investigate further,
vs flat [unverified] which conflates hallucination with weak grounding.

Architecture:
  1. Use LLMEngine.generate_from_prompt() to decompose answer into factoids
  2. For each factoid, embed using shared BioClinicalBERT
  3. Score against all retrieved chunks via cosine similarity
  4. Assign tier based on max similarity
  5. Return structured list with confidence signals per claim

No model training — reuses existing LLMEngine + BioClinicalBERT.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from typing import Any

import numpy as np
from sentence_transformers import util

from ..core.settings import settings
from ..inference.llm_engine import LLMEngine
from ..retrieval.embedding_engine import EmbeddingEngine

logger = logging.getLogger(__name__)


@dataclass
class Factoid:
    """Single atomic claim extracted from an answer and verified against context.

    Attributes:
        text: The factoid claim text.
        confidence_tier: One of ``"GROUNDED"``, ``"PARTIALLY_GROUNDED"``,
            or ``"UNGROUNDED"``.
        similarity_score: Maximum cosine similarity against all chunks.
        supporting_chunk_ids: Chunk IDs that support this factoid.
    """

    text: str
    confidence_tier: str  # "GROUNDED" | "PARTIALLY_GROUNDED" | "UNGROUNDED"
    similarity_score: float  # max cosine_sim against all chunks
    supporting_chunk_ids: list[str]  # chunk IDs that support this factoid


@dataclass
class FactoidVerificationResult:
    """Complete verification trace for a generated answer.

    Attributes:
        original_answer: The full answer text that was verified.
        factoids: Per-factoid verification results.
        summary_confidence: Majority tier across all factoids.
        grounding_rate: Fraction of factoids that are GROUNDED or
            PARTIALLY_GROUNDED.
    """

    original_answer: str
    factoids: list[Factoid]
    summary_confidence: str  # majority tier ("GROUNDED" | "PARTIALLY_GROUNDED" | "UNGROUNDED")
    grounding_rate: float  # fraction of factoids that are GROUNDED or PARTIALLY_GROUNDED
    

class FactoidVerifier:
    """Factoid-level verifier for diagnostic claims.

    Decomposes a diagnostic answer into atomic subject-predicate-object
    triples (factoids), verifies each independently against retrieved
    context, and assigns a three-tier confidence score.

    Implements the Strategy pattern via the ExplainabilityAttributor Protocol.
    """
    
    # Confidence thresholds (can be made configurable)
    THRESHOLD_GROUNDED = 0.72
    THRESHOLD_PARTIAL = 0.50
    
    def __init__(
        self,
        llm_engine: LLMEngine,
        embedding_engine: EmbeddingEngine,
    ) -> None:
        """Initialize the factoid verifier.

        Args:
            llm_engine: Shared LLM engine for factoid decomposition.
            embedding_engine: Shared embedding engine for similarity scoring.
        """
        self.llm_engine = llm_engine
        self.embedding_engine = embedding_engine
        # ChatML-formatted prompt for Qwen3.6. The prompt demands a JSON
        # array and nothing else. The model must produce valid JSON or
        # the strict-mode pipeline raises loudly.
        self.factoid_decomposition_prompt = (
            "<|im_start|>system\n"
            "You are a medical fact extraction system. Decompose a diagnostic "
            "statement into atomic subject-predicate-object claims. Output "
            "ONLY a JSON array. No prose, no markdown fences, no <think> "
            "blocks. Each array element is an object with a single 'claim' "
            "string field.\n\n"
            "Example input: \"The patient likely has PE given elevated D-dimer "
            "and recent surgery\"\n"
            "Example output: "
            '[{{"claim": "Patient has elevated D-dimer"}}, '
            '{{"claim": "Patient has recent surgery"}}, '
            '{{"claim": "Recent surgery increases PE risk"}}]\n'
            "<|im_end|>\n"
            "<|im_start|>user\n"
            "Extract factoids from this statement:\n\n{statement}\n\n"
            "Respond with ONLY the JSON array.\n"
            "<|im_end|>\n"
            "<|im_start|>assistant\n"
            "["
        )
    
    def verify_answer(
        self,
        answer: str,
        retrieved_chunks: list[dict[str, Any]],
    ) -> FactoidVerificationResult:
        """Verify a diagnostic answer by decomposing into factoids and grounding each.

        Args:
            answer: Full diagnostic response from the main agent.
            retrieved_chunks: Context chunks used to generate the answer.
                Each dict must contain at least a ``"text"`` key.

        Returns:
            A ``FactoidVerificationResult`` with per-factoid confidence scores.

        Raises:
            ValueError: If factoid extraction returns zero factoids or
                the LLM returns invalid JSON.
        """
        # Step 1: Extract factoids from answer using LLM
        factoids_raw = self._extract_factoids(answer)
        if not factoids_raw:
            raise ValueError("FactoidVerifier: extraction returned zero factoids")
        
        # Step 2: Score each factoid against retrieved chunks
        verified_factoids = []
        for factoid_text in factoids_raw:
            factoid = self._score_factoid(factoid_text, retrieved_chunks)
            verified_factoids.append(factoid)
        
        # Step 3: Compute summary statistics
        confidence_tiers = [f.confidence_tier for f in verified_factoids]
        grounded_count = sum(
            1 for tier in confidence_tiers
            if tier in ("GROUNDED", "PARTIALLY_GROUNDED")
        )
        grounding_rate = grounded_count / len(verified_factoids) if verified_factoids else 0.0
        
        # Determine majority tier
        if not confidence_tiers:
            summary_tier = "UNGROUNDED"
        elif grounding_rate >= 0.7:
            summary_tier = "GROUNDED"
        elif grounding_rate >= 0.4:
            summary_tier = "PARTIALLY_GROUNDED"
        else:
            summary_tier = "UNGROUNDED"
        
        return FactoidVerificationResult(
            original_answer=answer,
            factoids=verified_factoids,
            summary_confidence=summary_tier,
            grounding_rate=grounding_rate,
        )
    
    def _extract_factoids(self, answer: str) -> list[str]:
        """Use the LLM to decompose an answer into atomic factoids.

        Args:
            answer: Full diagnostic response.

        Returns:
            List of factoid claim strings.

        Raises:
            ValueError: If the LLM returns invalid JSON or no factoids.
        """
        prompt = self.factoid_decomposition_prompt.replace("{statement}", answer)

        try:
            llm_result = self.llm_engine.generate_from_prompt(
                prompt,
                max_tokens=settings.max_tokens,
            )
            pkv = llm_result.get("past_key_values")
            if pkv is not None:
                self.llm_engine.compress_kv_cache(pkv)
            # Strict mode: the LLM engine contract guarantees an "answer" key;
            # a missing key is a programmer error and surfaces via KeyError.
            response_text = llm_result["answer"].strip()

            # Strip <think> blocks from Qwen3.6 output
            if "<think>" in response_text:
                think_end = response_text.find("</think>")
                if think_end != -1:
                    response_text = response_text[think_end + len("</think>"):].strip()

            # The prompt prefills the assistant turn with "[" so the
            # model naturally continues with JSON array content. Prepend
            # the opening bracket so our parser sees a balanced array.
            stripped = "[" + response_text.lstrip()
            if not stripped.startswith("["):
                raise ValueError(
                    "Strict Mode Violation: Factoid LLM did not produce "
                    f"a JSON array (first 200 chars): {stripped[:200]}"
                )

            depth = 0
            end = -1
            for i, ch in enumerate(stripped):
                if ch == "[":
                    depth += 1
                elif ch == "]":
                    depth -= 1
                    if depth == 0:
                        end = i
                        break
            if end == -1:
                raise ValueError(
                    "Strict Mode Violation: Factoid LLM JSON array is "
                    f"unterminated (first 200 chars): {stripped[:200]}"
                )

            factoids_json = json.loads(stripped[: end + 1])
            if not isinstance(factoids_json, list):
                raise ValueError(
                    "Strict Mode Violation: Factoid LLM output is not a "
                    f"JSON array: {type(factoids_json).__name__}"
                )

            factoids = [
                f.get("claim", f) if isinstance(f, dict) else f
                for f in factoids_json
            ]
            clean = [f for f in factoids if f and isinstance(f, str)]
            if not clean:
                raise ValueError(
                    "Strict Mode Violation: Factoid LLM returned zero "
                    "non-empty claims."
                )
            return clean

        except (KeyError, json.JSONDecodeError) as e:
            raise ValueError(
                f"Strict Mode Violation: Factoid extraction failed: {e}"
            ) from e
    
    def _score_factoid(
        self,
        factoid_text: str,
        retrieved_chunks: list[dict[str, Any]],
    ) -> Factoid:
        """Score a single factoid against all retrieved chunks.

        Args:
            factoid_text: Atomic claim to verify.
            retrieved_chunks: Context chunks to score against.

        Returns:
            A ``Factoid`` with confidence tier and supporting chunk IDs.
        """
        if not retrieved_chunks:
            return Factoid(
                text=factoid_text,
                confidence_tier="UNGROUNDED",
                similarity_score=0.0,
                supporting_chunk_ids=[],
            )
        
        # Embed factoid
        factoid_embedding = self.embedding_engine.encode([factoid_text])[0]
        
        # Embed all chunks
        chunk_texts = [
            c.get("text", c.get("content", ""))
            for c in retrieved_chunks
        ]
        chunk_embeddings = self.embedding_engine.encode(chunk_texts)
        
        # Compute cosine similarities
        similarities = util.cos_sim(
            factoid_embedding.reshape(1, -1),
            chunk_embeddings
        )[0].cpu().numpy()
        
        max_similarity = float(np.max(similarities))
        top_k = 3
        top_indices = np.argsort(similarities)[-top_k:][::-1]
        supporting_chunk_ids = [
            retrieved_chunks[idx].get("chunk_id", f"chunk_{idx}")
            for idx in top_indices
        ]
        
        # Assign confidence tier
        if max_similarity >= self.THRESHOLD_GROUNDED:
            tier = "GROUNDED"
        elif max_similarity >= self.THRESHOLD_PARTIAL:
            tier = "PARTIALLY_GROUNDED"
        else:
            tier = "UNGROUNDED"
        
        return Factoid(
            text=factoid_text,
            confidence_tier=tier,
            similarity_score=max_similarity,
            supporting_chunk_ids=supporting_chunk_ids,
        )
    
    def format_verification_summary(
        self,
        result: FactoidVerificationResult,
    ) -> str:
        """Format a verification result as a human-readable summary.

        Args:
            result: Verification result from ``verify_answer()``.

        Returns:
            Multi-line string summarizing per-factoid confidence tiers.
        """
        lines = [
            f"=== Factoid Verification Summary ===",
            f"Overall Confidence: {result.summary_confidence}",
            f"Grounding Rate: {result.grounding_rate:.1%}",
            f"Total Factoids: {len(result.factoids)}",
            "",
        ]
        
        for i, factoid in enumerate(result.factoids, 1):
            tier_emoji = {
                "GROUNDED": "✓",
                "PARTIALLY_GROUNDED": "~",
                "UNGROUNDED": "✗",
            }.get(factoid.confidence_tier, "?")
            
            lines.append(
                f"{tier_emoji} [{factoid.confidence_tier:20s}] ({factoid.similarity_score:.3f})"
            )
            lines.append(f"   {factoid.text[:100]}")
        
        return "\n".join(lines)
