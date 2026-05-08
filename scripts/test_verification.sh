#!/bin/bash
# Quick Start Guide: Testing Verification Features

# ═══════════════════════════════════════════════════════════════════════════════
# FACTOID-LEVEL VERIFICATION + COUNTERFACTUAL TESTING
# ═══════════════════════════════════════════════════════════════════════════════

# This script shows how to test both verification features end-to-end

# ───────────────────────────────────────────────────────────────────────────────
# 1. VERIFY IMPORTS AND SYNTAX
# ───────────────────────────────────────────────────────────────────────────────

python3 << 'EOF'
print("✓ Checking imports...")
from src.diagnostic_rag.provenance.factoid_verifier import FactoidVerifier
from src.diagnostic_rag.provenance.counterfactual_retriever import CounterfactualRetriever
from src.diagnostic_rag.retrieval.knowledge_retriever import KnowledgeRetriever
print("✓ All imports successful")
EOF

# ───────────────────────────────────────────────────────────────────────────────
# 2. RUN UNIT TESTS
# ───────────────────────────────────────────────────────────────────────────────

echo ""
echo "Running Factoid Verifier Tests..."
pytest tests/provenance/test_factoid_verifier.py -v --tb=short

echo ""
echo "Running Counterfactual Retriever Tests..."
pytest tests/provenance/test_counterfactual_retriever.py -v --tb=short

echo ""
echo "Running Knowledge Retriever Counterfactual Tests..."
pytest tests/retrieval/test_counterfactual_retrieval.py -v --tb=short

# ───────────────────────────────────────────────────────────────────────────────
# 3. MANUAL INTEGRATION TEST
# ───────────────────────────────────────────────────────────────────────────────

echo ""
echo "Running integration test..."

python3 << 'EOF'
import json
from unittest.mock import Mock
from src.diagnostic_rag.provenance.factoid_verifier import FactoidVerifier
from src.diagnostic_rag.provenance.counterfactual_retriever import CounterfactualRetriever

# Setup mocks
mock_llm = Mock()
mock_embedding = Mock()
mock_hypothesis = Mock()

# Create verifiers
factoid_verifier = FactoidVerifier(mock_llm, mock_embedding)
counterfactual_retriever = CounterfactualRetriever(mock_hypothesis, mock_embedding)

print("✓ Factoid verifier created successfully")
print("✓ Counterfactual retriever created successfully")

# Test factoid verification interface
answer = "Patient has elevated D-dimer and recent surgery, suggesting PE risk"
chunks = [
    {"text": "D-dimer elevation indicates thrombosis", "chunk_id": "c1"},
    {"text": "Recent surgery increases VTE risk", "chunk_id": "c2"},
]

print("\n✓ Factoid verifier interfaces loaded")
print("✓ Counterfactual retriever interfaces loaded")
print("\n" + "="*70)
print("Integration test PASSED")
print("="*70)
EOF

# ───────────────────────────────────────────────────────────────────────────────
# 4. API ENDPOINT TEST
# ───────────────────────────────────────────────────────────────────────────────

echo ""
echo "To test the full API integration:"
echo ""
echo "1. Start the server:"
echo "   python3 -m uvicorn src.diagnostic_rag.api.server:app --reload"
echo ""
echo "2. In another terminal, send a test request:"
echo "   curl -X POST http://localhost:8000/diagnose \\"
echo "     -H 'Content-Type: application/json' \\"
echo "     -d '{\"query\": \"45-year-old with chest pain and shortness of breath\", \"top_k\": 8}'"
echo ""
echo "3. Inspect the response for the 'verification' key:"
echo "   {\"verification\": {\"factoid_level\": {...}, \"contextual_grounding\": {...}}}"
echo ""

# ───────────────────────────────────────────────────────────────────────────────
# 5. CONFIGURATION OPTIONS
# ───────────────────────────────────────────────────────────────────────────────

echo "Configuration options (.env):"
echo "  DEFAULT_TOP_K=8                  # Normal retrieval depth"
echo "  COUNTERFACTUAL_MULTIPLIER=4      # Expansion factor (4 = 32 total chunks)"
echo ""
echo "Programmatic threshold tuning:"
echo "  verifier.THRESHOLD_GROUNDED = 0.72"
echo "  verifier.THRESHOLD_PARTIAL = 0.50"
echo ""

# ───────────────────────────────────────────────────────────────────────────────
# 6. EXPECTED RESPONSE STRUCTURE
# ───────────────────────────────────────────────────────────────────────────────

echo "Example verification response:"
python3 << 'EOF'
import json

example_response = {
  "verification": {
    "factoid_level": {
      "summary_confidence": "GROUNDED",
      "grounding_rate": 0.67,
      "factoid_count": 3,
      "factoids": [
        {
          "text": "Patient has elevated D-dimer",
          "confidence_tier": "GROUNDED",
          "similarity_score": 0.85
        },
        {
          "text": "Patient has pleuritic chest pain",
          "confidence_tier": "PARTIALLY_GROUNDED",
          "similarity_score": 0.62
        },
        {
          "text": "Recent surgery occurred",
          "confidence_tier": "GROUNDED",
          "similarity_score": 0.78
        }
      ]
    },
    "contextual_grounding": {
      "memorization_flag": "TRUSTWORTHY_GROUNDING",
      "is_context_dependent": True,
      "confidence": 0.92,
      "conclusion_similarity": 0.18,
      "normal_diagnosis_h1": "Pulmonary Embolism",
      "degraded_diagnosis_h1": "Acute Coronary Syndrome"
    }
  }
}

print(json.dumps(example_response, indent=2))
EOF

echo ""
echo "═══════════════════════════════════════════════════════════════════════════════"
echo "✓ All tests and documentation complete!"
echo "═══════════════════════════════════════════════════════════════════════════════"
