"""
Tests for factoid-level verification with tiered confidence scoring.

Coverage:
- Factoid decomposition from answer text
- 3-tier confidence scoring (GROUNDED | PARTIALLY_GROUNDED | UNGROUNDED)
- Summary statistics (grounding_rate, majority tier)
- Edge cases (empty answers, no chunks, extraction failures)
"""

from __future__ import annotations

import pytest
from unittest.mock import Mock, MagicMock
import numpy as np

from src.diagnostic_rag.provenance.factoid_verifier import (
    FactoidVerifier,
    Factoid,
    FactoidVerificationResult,
)


@pytest.fixture
def mock_llm_engine() -> Mock:
    """Mock LLMEngine for factoid decomposition."""
    engine = Mock()
    
    def mock_generate(prompt: str, max_tokens: int = 512) -> dict:
        # Simulate LLM extracting factoids from a diagnostic statement.
        # NOTE: The factoid prompt prefills "[" as the last assistant
        # token so the model naturally continues with JSON content.
        # The mock therefore returns content WITHOUT a leading "[" —
        # matching what the real model would produce after the prefill.
        return {
            "answer": (
                '{"claim": "Patient has elevated D-dimer"},'
                '{"claim": "Patient has pleuritic chest pain"},'
                '{"claim": "Recent surgery increases PE risk"}'
                ']'
            )
        }
    
    engine.generate_from_prompt.side_effect = mock_generate
    return engine


@pytest.fixture
def mock_embedding_engine() -> Mock:
    """Mock EmbeddingEngine for factoid scoring."""
    engine = Mock()
    
    # Mock encoding to return random but consistent embeddings
    def mock_encode(texts: list[str]) -> np.ndarray:
        return np.random.randn(len(texts), 768).astype(np.float32)
    
    engine.encode.side_effect = mock_encode
    return engine


@pytest.fixture
def verifier(mock_llm_engine: Mock, mock_embedding_engine: Mock) -> FactoidVerifier:
    """Create a factoid verifier with mocked engines."""
    return FactoidVerifier(
        llm_engine=mock_llm_engine,
        embedding_engine=mock_embedding_engine,
    )


class TestFactoidExtraction:
    """Test factoid decomposition from answers."""
    
    def test_extract_factoids_from_json(
        self,
        verifier: FactoidVerifier,
    ) -> None:
        """Test LLM-based factoid extraction with valid JSON response."""
        answer = "The patient likely has PE given elevated D-dimer and recent surgery"
        factoids = verifier._extract_factoids(answer)
        
        assert len(factoids) == 3
        assert "elevated D-dimer" in factoids[0]
        assert "pleuritic chest pain" in factoids[1]
        assert "PE risk" in factoids[2]
    
    def test_extract_factoids_raises_on_invalid_json(
        self,
        mock_llm_engine: Mock,
        mock_embedding_engine: Mock,
    ) -> None:
        """Strict mode: raises when LLM output is not parseable JSON.

        The prompt prefills ``[`` as the last assistant token. We prepend
        that before parsing. If the continuation isn't valid JSON
        content followed by ``]``, raise loudly — no silent bullet or
        sentence-split fallback.
        """
        mock_llm_engine.generate_from_prompt.side_effect = lambda prompt, max_tokens=512: {
            "answer": "this is not JSON at all, no closing bracket either"
        }

        verifier = FactoidVerifier(
            llm_engine=mock_llm_engine,
            embedding_engine=mock_embedding_engine,
        )

        answer = "The patient has fever and cough."
        with pytest.raises(ValueError, match="Strict Mode Violation"):
            verifier._extract_factoids(answer)

    def test_extract_factoids_preserves_full_answer_and_template_braces(
        self,
        mock_llm_engine: Mock,
        mock_embedding_engine: Mock,
    ) -> None:
        """Test extraction does not truncate and does not break on literal JSON braces."""
        captured_prompt: dict[str, str] = {}

        def capture_prompt(prompt: str, max_tokens: int = 512) -> dict:
            captured_prompt["value"] = prompt
            return {"answer": '{"claim": "Patient has elevated D-dimer"}]'}

        mock_llm_engine.generate_from_prompt.side_effect = capture_prompt
        verifier = FactoidVerifier(
            llm_engine=mock_llm_engine,
            embedding_engine=mock_embedding_engine,
        )

        long_suffix = "X" * 2100
        answer = f"The patient has chest pain. {long_suffix}"

        factoids = verifier._extract_factoids(answer)

        assert factoids == ["Patient has elevated D-dimer"]
        assert long_suffix in captured_prompt["value"]
        assert "{statement}" not in captured_prompt["value"]


class TestFactoidScoring:
    """Test confidence tier assignment for individual factoids."""
    
    def test_score_factoid_grounded(
        self,
        verifier: FactoidVerifier,
    ) -> None:
        """Test factoid with high similarity (GROUNDED tier)."""
        # Set threshold to 0.72 for GROUNDED
        verifier.THRESHOLD_GROUNDED = 0.72
        verifier.THRESHOLD_PARTIAL = 0.50
        
        factoid_text = "Patient has elevated D-dimer"
        chunks = [
            {
                "text": "Elevated D-dimer is a marker of thrombus formation",
                "chunk_id": "chunk_1",
            },
            {
                "text": "D-dimer > 500 ng/mL suggests PE",
                "chunk_id": "chunk_2",
            },
        ]
        
        # Return identical embeddings so cosine similarity is maximized.
        verifier.embedding_engine.encode = Mock(
            side_effect=lambda texts: np.ones((len(texts), 768), dtype=np.float32)
        )
        
        result = verifier._score_factoid(factoid_text, chunks)
        
        assert result.confidence_tier == "GROUNDED"
        assert result.similarity_score >= verifier.THRESHOLD_GROUNDED
        assert len(result.supporting_chunk_ids) > 0
    
    def test_score_factoid_ungrounded(
        self,
        verifier: FactoidVerifier,
    ) -> None:
        """Test factoid with low similarity (UNGROUNDED tier)."""
        verifier.THRESHOLD_GROUNDED = 0.72
        verifier.THRESHOLD_PARTIAL = 0.50
        
        factoid_text = "Patient has pink elephants"
        chunks = [
            {
                "text": "Medical facts about common diseases",
                "chunk_id": "chunk_1",
            },
        ]
        
        # Mock low similarity (close to 0)
        # This will be tested via the actual similarity computation
        result = verifier._score_factoid(factoid_text, chunks)
        
        # Should be UNGROUNDED or PARTIALLY_GROUNDED
        assert result.confidence_tier in ["PARTIALLY_GROUNDED", "UNGROUNDED"]
    
    def test_score_factoid_empty_chunks(
        self,
        verifier: FactoidVerifier,
    ) -> None:
        """Test factoid scoring with no chunks returns UNGROUNDED."""
        factoid_text = "Some diagnostic claim"
        chunks: list[dict] = []
        
        result = verifier._score_factoid(factoid_text, chunks)
        
        assert result.confidence_tier == "UNGROUNDED"
        assert result.similarity_score == 0.0
        assert result.supporting_chunk_ids == []


class TestVerificationResult:
    """Test aggregation of factoid verification results."""
    
    def test_verify_answer_with_mixed_confidence(
        self,
        verifier: FactoidVerifier,
    ) -> None:
        """Test answer verification produces correct summary statistics."""
        answer = "The patient likely has PE given elevated D-dimer and recent surgery"
        chunks = [
            {"text": "D-dimer elevation indicates thrombus", "chunk_id": "c1"},
            {"text": "Recent surgery increases VTE risk", "chunk_id": "c2"},
            {"text": "Common cold symptoms include cough", "chunk_id": "c3"},
        ]
        
        result = verifier.verify_answer(answer, chunks)
        
        assert isinstance(result, FactoidVerificationResult)
        assert result.original_answer == answer
        assert len(result.factoids) > 0
        assert 0.0 <= result.grounding_rate <= 1.0
        assert result.summary_confidence in ["GROUNDED", "PARTIALLY_GROUNDED", "UNGROUNDED"]
    
    def test_verify_answer_grounding_rate_calculation(
        self,
        verifier: FactoidVerifier,
    ) -> None:
        """Test grounding_rate reflects fraction of grounded factoids."""
        answer = "Simple diagnostic claim"
        chunks = [{"text": "Relevant medical information", "chunk_id": "c1"}]
        
        result = verifier.verify_answer(answer, chunks)
        
        # Grounding rate should be between 0 and 1
        assert isinstance(result.grounding_rate, float)
        assert 0.0 <= result.grounding_rate <= 1.0


class TestFormatting:
    """Test human-readable output formatting."""
    
    def test_format_verification_summary(
        self,
        verifier: FactoidVerifier,
    ) -> None:
        """Test formatting of verification result for display."""
        factoid1 = Factoid(
            text="Patient has elevated D-dimer",
            confidence_tier="GROUNDED",
            similarity_score=0.85,
            supporting_chunk_ids=["c1", "c2"],
        )
        factoid2 = Factoid(
            text="Patient has hallucinations",
            confidence_tier="UNGROUNDED",
            similarity_score=0.15,
            supporting_chunk_ids=[],
        )
        
        result = FactoidVerificationResult(
            original_answer="Complex diagnostic statement",
            factoids=[factoid1, factoid2],
            summary_confidence="PARTIALLY_GROUNDED",
            grounding_rate=0.5,
        )
        
        summary = verifier.format_verification_summary(result)
        
        assert "Factoid Verification Summary" in summary
        assert "PARTIALLY_GROUNDED" in summary
        assert "50.0%" in summary  # grounding rate
        assert "✓" in summary or "~" in summary or "✗" in summary  # emoji for tiers


class TestEdgeCases:
    """Test edge cases and error handling."""
    
    def test_verify_empty_answer(
        self,
        verifier: FactoidVerifier,
    ) -> None:
        """Test verification with empty answer string."""
        answer = ""
        chunks = [{"text": "Some chunk", "chunk_id": "c1"}]
        
        result = verifier.verify_answer(answer, chunks)
        
        assert result.original_answer == ""
        assert isinstance(result.grounding_rate, float)
    
    def test_verify_no_chunks(
        self,
        verifier: FactoidVerifier,
    ) -> None:
        """Test verification with no retrieved chunks."""
        answer = "Patient has fever"
        chunks: list[dict] = []
        
        result = verifier.verify_answer(answer, chunks)
        
        assert result.summary_confidence == "UNGROUNDED"
        assert result.grounding_rate == 0.0
    
    def test_threshold_configuration(
        self,
        verifier: FactoidVerifier,
    ) -> None:
        """Test that confidence thresholds are configurable."""
        # Thresholds should be modifiable for per-session calibration
        original_grounded = verifier.THRESHOLD_GROUNDED
        original_partial = verifier.THRESHOLD_PARTIAL
        
        verifier.THRESHOLD_GROUNDED = 0.80  # Stricter
        verifier.THRESHOLD_PARTIAL = 0.60
        
        assert verifier.THRESHOLD_GROUNDED == 0.80
        assert verifier.THRESHOLD_PARTIAL == 0.60
        
        # Restore
        verifier.THRESHOLD_GROUNDED = original_grounded
        verifier.THRESHOLD_PARTIAL = original_partial

    def test_verify_answer_raises_on_zero_factoids(
        self,
        mock_llm_engine: Mock,
        mock_embedding_engine: Mock,
    ) -> None:
        """Strict mode: verify_answer raises when extraction produces zero factoids.

        The prompt prefills ``[`` so an empty array looks like ``]``
        after the continuation. No silent sentence-split fallback —
        the caller must see the failure and decide.
        """
        mock_llm_engine.generate_from_prompt.side_effect = lambda prompt, max_tokens=512: {
            "answer": "]"
        }

        verifier = FactoidVerifier(
            llm_engine=mock_llm_engine,
            embedding_engine=mock_embedding_engine,
        )

        answer = "Patient has elevated D-dimer. Patient likely has PE."
        chunks = [{"text": "D-dimer is a marker", "chunk_id": "c1"}]

        with pytest.raises(ValueError, match="Strict Mode Violation"):
            verifier.verify_answer(answer, chunks)
