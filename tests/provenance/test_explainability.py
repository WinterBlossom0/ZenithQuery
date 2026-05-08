import pytest
import numpy as np
from unittest.mock import Mock

from src.diagnostic_rag.provenance.explainability import SymptomImportanceExplainer

class DummyEmbeddingEngine:
    """Mock embedding engine that returns predictable vectors for testing mathematical bounds."""
    def encode_query(self, text: str):
        text = text.lower()
        if "migraine" in text:
            return np.array([[1.0, 0.0, 0.0]])
        elif "stroke" in text:
            return np.array([[-1.0, 0.0, 0.0]])
        elif "headache" in text:
            return np.array([[0.8, 0.2, 0.0]])
        elif "numbness" in text:
            return np.array([[-0.8, 0.2, 0.0]])
        elif "fever" in text:
            return np.array([[0.0, 1.0, 0.0]])
        else:
            return np.array([[0.0, 0.0, 1.0]])

@pytest.fixture
def explainer():
    engine = DummyEmbeddingEngine()
    return SymptomImportanceExplainer(embedding_engine=engine)

class TestZeroShotExplainability:
    
    def test_symptom_importance_bounds(self, explainer):
        """Test that symptom importance correctly normalizes to 100%."""
        symptoms = ["headache", "fever"]
        diagnosis = "migraine"
        
        result = explainer.explain(diagnosis, symptoms)
        
        # Check normalization
        assert sum(result.values()) == pytest.approx(100.0)
        
        # 'headache' is much closer to 'migraine' [1,0,0] vs [0.8,0.2,0]
        # 'fever' [0,1,0] has zero similarity
        assert result["headache"] > result["fever"]
        
    def test_contrastive_alignment(self, explainer):
        """Test that symptoms correctly polarize between H1 and H2."""
        symptoms = ["headache", "numbness", "fever"]
        h1 = "migraine"
        h2 = "stroke"
        
        results = explainer.contrastive_explain(h1, h2, symptoms)
        
        # Parse results
        lean_map = {r["symptom"]: r["lean"] for r in results}
        
        # Headache should lean towards Migraine (H1)
        assert lean_map["headache"] == "H1"
        
        # Numbness should lean towards Stroke (H2)
        assert lean_map["numbness"] == "H2"
        
        # Fever is orthogonal to both (Shared/None)
        assert lean_map["fever"] == "Shared"
        
    def test_literature_consensus_strong_agreement(self, explainer):
        """Test that identical chunks return high consensus."""
        chunk1 = Mock(text="migraine is bad")
        chunk2 = Mock(text="migraine is bad")
        chunk3 = Mock(text="migraine is bad")
        
        result = explainer.analyze_consensus([chunk1, chunk2, chunk3])
        assert result["status"] == "Strong Agreement"
        assert result["score"] > 0.85

    def test_literature_consensus_high_variance(self, explainer):
        """Test that orthogonal chunks return low consensus."""
        chunk1 = Mock(text="migraine is bad")
        chunk2 = Mock(text="fever is bad")
        chunk3 = Mock(text="something else")
        
        result = explainer.analyze_consensus([chunk1, chunk2, chunk3])
        assert result["status"] == "Conflicting / High Variance"
        assert result["score"] < 0.70
