"""
VERIFICATION FEATURES — Factoid-Level Grounding + Counterfactual Testing

This document explains two new verification systems added to ZenithQuery for detecting
hallucination and memorization in medical diagnostic reasoning.

═══════════════════════════════════════════════════════════════════════════════════

## FEATURE 1: FACTOID-LEVEL VERIFICATION WITH TIERED CONFIDENCE

### What It Does

Instead of a binary [grounded|ungrounded] tag, ZenithQuery now:

1. **Decomposes each answer into atomic factoids** (subject-predicate-object triples)
   - Example: "Patient likely has PE given elevated D-dimer, pleuritic pain, and recent surgery"
   - Becomes: 
     - Factoid 1: "Patient has elevated D-dimer"
     - Factoid 2: "Patient has pleuritic chest pain"
     - Factoid 3: "Recent surgery increases PE risk"

2. **Verifies each factoid independently** against retrieved chunks
   - Uses BioClinical PubMedBERT embeddings (shared with retrieval)
   - Computes cosine similarity of factoid embedding against all chunk embeddings
   - Takes max similarity as support level

3. **Assigns 3-tier confidence per factoid**
   - **GROUNDED** (✓): similarity ≥ 0.72 → well-supported by literature
   - **PARTIALLY_GROUNDED** (~): 0.50 ≤ similarity < 0.72 → weak/indirect support
   - **UNGROUNDED** (✗): similarity < 0.50 → little/no basis in retrieved context

### Why This Matters for Clinical Use

Clinicians see [Partially Grounded] and know: "The model has *some* basis, but evidence is weak 
— I should investigate further." vs [Ungrounded] which could mean random hallucination.

In practice:
- A diagnostic sentence with 3 factoids (e.g., H1 + 2 risk factors) might have grounding 
  breakdown like: [✓ GROUNDED, ~ PARTIALLY_GROUNDED, ✗ UNGROUNDED]
- Clinician notes the third claim lacks literature support and adjusts confidence accordingly
- This catches nuanced failures earlier than sentence-level checking

### Configuration

Thresholds can be tuned per-session using your SQLite differential tracking logs:

```python
from src.diagnostic_rag.provenance.factoid_verifier import FactoidVerifier

verifier = FactoidVerifier(llm_engine, embedding_engine)

# Default thresholds (0.72, 0.50)
result = verifier.verify_answer(answer, retrieved_chunks)

# Adaptive thresholds (stricter for critical diagnoses)
verifier.THRESHOLD_GROUNDED = 0.80
verifier.THRESHOLD_PARTIAL = 0.60
result = verifier.verify_answer(answer, retrieved_chunks)
```

### API Response Structure

```json
{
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
          "text": "Recent surgery increases PE risk",
          "confidence_tier": "PARTIALLY_GROUNDED",
          "similarity_score": 0.62
        },
        {
          "text": "Patient has hallucinations",
          "confidence_tier": "UNGROUNDED",
          "similarity_score": 0.18
        }
      ]
    }
  }
}
```

### Implementation Details

- **Factoid extraction**: Uses shared LLMEngine with zero-shot prompt (no training)
  - Prompt: "Decompose this diagnostic claim into atomic subject-predicate-object triples"
  - LLM returns JSON array of factoids
  - Fallback to sentence splitting if LLM extraction fails

- **Scoring**: Reuses existing BioClinicalBERT + turbovec infrastructure
  - No new models loaded
  - Each factoid embedded once, scored against all chunks via cosine_sim
  - Top-3 supporting chunks tracked per factoid

- **Cost**: ~0.1-0.2s per answer (LLM decomposition + batch embedding)

───────────────────────────────────────────────────────────────────────────────────

## FEATURE 2: RETRIEVAL COUNTERFACTUAL TESTING (MEMORIZATION DETECTION)

### What It Does

After generation, re-run diagnosis with *deliberately degraded* retrieval chunks.

**If diagnosis stays the same → model is answering from parametric memory** 
→ Flag: [⚠ POSSIBLE_MEMORIZATION]

**If diagnosis changes → model genuinely grounds in retrieval** 
→ Flag: [TRUSTWORTHY_GROUNDING]

This catches a subtle failure mode that factoid-level verification misses:
The model's output *tokens* match the retrieved context (appears grounded), 
but the model would say the *same thing* even without retrieval.

### Example Scenario

**Normal retrieval (top 8 chunks)**
- Retrieved: PE risk factors (D-dimer, recent surgery, SOB)
- Model generates: "H1: Pulmonary Embolism"

**Degraded retrieval (bottom 8 chunks from expanded set)**
- Retrieved: Completely different topics (GI bleeds, COPD, etc.)
- Model generates: "H1: Pulmonary Embolism" ← Same diagnosis!

**Interpretation**: Model is likely memorizing the word "Pulmonary Embolism" from training data, 
not reasoning about this specific patient's presentation.

### Configuration

User-configured `top_k` is respected:

```bash
# .env
DEFAULT_TOP_K=8                    # Normal retrieval depth
COUNTERFACTUAL_MULTIPLIER=4        # Retrieve 32 chunks total (8*4)
                                   # Use [0:8] for normal, [24:32] for degraded
```

Zero hardcoding — always uses user's config:
```python
user_top_k = settings.top_k  # 8
all_chunks = retrieve(query, top_k=user_top_k * settings.counterfactual_multiplier)  # 32
normal_chunks = all_chunks[:user_top_k]        # [0:8]
degraded_chunks = all_chunks[-user_top_k:]     # [24:32]
```

### API Response Structure

```json
{
  "verification": {
    "contextual_grounding": {
      "memorization_flag": "TRUSTWORTHY_GROUNDING",
      "is_context_dependent": true,
      "confidence": 0.92,
      "conclusion_similarity": 0.18,
      "normal_diagnosis_h1": "Myocardial Infarction",
      "degraded_diagnosis_h1": "Pneumonia"
    }
  }
}
```

**Flag Interpretation:**
- **TRUSTWORTHY_GROUNDING**: Diagnosis changes with different chunks (confidence ≥ 0.7)
  - Use the answer with confidence
  
- **⚠ POSSIBLE_MEMORIZATION**: Diagnosis stays same with degraded chunks
  - Investigate further: is the diagnosis a common pattern the model memorized?
  - Consider asking follow-up questions to disambiguate
  
- **TEST_UNAVAILABLE**: Insufficient chunks for testing
  - Fall back to factoid-level verification

### Confidence Scoring

```
conclusion_similarity (cosine)  | confidence | interpretation
────────────────────────────────┼────────────┼──────────────────────
     > 0.95                      |   0.95     | Very confident memorization
0.85 - 0.95                      |   0.70     | Moderate memorization signal
0.60 - 0.85                      |   0.50     | Weak grounding signal
     < 0.60                      |   0.90     | Strong trustworthy grounding
```

### Implementation Details

- **Retrieval multiplication**: Uses existing turbovec index
  - No retraining; zero new infrastructure
  - Respects user config for all multiplier values (≥2)
  
- **Hypothesis comparison**: Reuses CompetingHypothesisEngine
  - Runs hypothesis generation twice (normal → degraded)
  - Compares H1 diagnosis strings via BioClinicalBERT cosine similarity
  
- **Cost**: 1 extra hypothesis generation (~0.5-1s)
  - Negligible since LLM is shared and already loaded for main diagnosis

───────────────────────────────────────────────────────────────────────────────────

## INTEGRATION WITH MAIN PIPELINE

Both features are **automatically enabled** in `/diagnose` endpoint:

```python
# POST /diagnose
# 1. Router decides if RAG needed
# 2. Retrieval (with counterfactual support)
#    - Search 2x expanded chunks
#    - Split into normal + degraded sets
# 3. Hypothesis generation (normal chunks)
# 4. Main agent diagnosis (normal chunks)
# 5. Factoid verification ← NEW
# 6. Counterfactual testing ← NEW
# 7. Memory agent updates
```

### Disabling Features (if needed)

To skip verification for performance reasons:

```python
# In api/server.py
# Comment out these lines:
# factoid_verification = _get_factoid_verifier().verify_answer(...)
# counterfactual_result = _get_counterfactual_retriever().test_context_dependency(...)

# Response will exclude "verification" key
```

───────────────────────────────────────────────────────────────────────────────────

## TESTING

Run unit tests:

```bash
# Factoid verifier tests
pytest tests/provenance/test_factoid_verifier.py -v

# Counterfactual retriever tests
pytest tests/provenance/test_counterfactual_retriever.py -v

# Knowledge retriever counterfactual split tests
pytest tests/retrieval/test_counterfactual_retrieval.py -v
```

───────────────────────────────────────────────────────────────────────────────────

## MEDICAL SAFETY NOTES

### Factoid-Level Verification

✓ **Catches**: Subtle claims that are weakly grounded (~ tier)
✗ **Misses**: Internally consistent hallucinations (e.g., model fabricates entire chain 
   of reasoning where each factoid appears grounded against random chunks)

**Guidance**: Use [PARTIALLY_GROUNDED] as a "flag for review", not a veto.
Clinicians should investigate further rather than automatically discounting.

### Counterfactual Testing

✓ **Catches**: Memorized diagnoses (model says same thing regardless of retrieval)
✗ **Misses**: Over-parameterized memorization (model memorized diagnostic logic, not just labels)

**Guidance**: If [POSSIBLE_MEMORIZATION], ask clarifying questions:
- "What specific findings led to this diagnosis?"
- "How would your assessment change if the patient had [opposite finding]?"

### Combined Use

These systems are **complementary**:
- Factoid-level: Granular claim-by-claim verification
- Counterfactual: High-level context-dependency check

Use both signals together:
- ✓✓ Both GROUNDED + TRUSTWORTHY_GROUNDING → High confidence answer
- ✓✗ GROUNDED + POSSIBLE_MEMORIZATION → Mixed signal; investigate
- ✗✓ PARTIALLY_GROUNDED + TRUSTWORTHY_GROUNDING → Grounded despite weak support
- ✗✗ UNGROUNDED + POSSIBLE_MEMORIZATION → Very high risk; do not rely

───────────────────────────────────────────────────────────────────────────────────

## FUTURE EXTENSIONS

1. **Per-session threshold calibration**: Track false-positive rates (clinician corrections)
   and adjust THRESHOLD_GROUNDED / THRESHOLD_PARTIAL over time

2. **Discriminative evidence scoring**: Extend factoid verification to rank evidence by
   how much it discriminates between H1 and H2 (competitive hypothesis framing)

3. **Ensemble verification**: Combine factoid + counterfactual + perturbation attribution
   (existing PerturbationAttributor) for three-way confidence signal

4. **Session-level memorization tracking**: Accumulate counterfactual test results per
   session to estimate model's "context dependency ratio"

═══════════════════════════════════════════════════════════════════════════════════
"""

# This is a documentation-only file. No executable code.
