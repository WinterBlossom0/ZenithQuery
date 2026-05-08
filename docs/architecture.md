# Architecture

`backend/` is the production backend.

## Pipeline

1. Query received via FastAPI (`backend/main.py`)
2. Document retrieval via TurboQuant index (`backend/retriever.py`)
3. Working memory state update (`backend/memory.py`)
4. LLM answer generation with state-aware context (`backend/generator.py`)
5. XAI attribution linking (`backend/xai.py`)
6. Optional corpus auto-update from PubMed (`backend/corpus_manager.py`)

## Runtime Contract

- HuggingFace transformers with 4-bit NF4 quantization on GPU
- TurboQuant for KV cache compression (best-effort, graceful fallback)
- Sentence transformers for embedding
- No external API dependencies for inference

## Explainability API Contract

The `POST /diagnose` response includes an `explainability` key **if and only if** the request is routed to the RAG branch (`route === "rag"`). When the route is `"direct"` or `"clarification"`, the `explainability` key is omitted entirely — no partial or empty payloads are returned.

The `explainability` object contains exactly 11 keys. Each key's payload includes a `latency_ms` field (positive number, milliseconds measured server-side) and a `seed` field (`number | null`).

### Schema (TypeScript-style)

```ts
interface Explainability {
  shapley: ShapleyPayload;
  integrated_evidence: IntegratedEvidencePayload;
  nnls_decomposition: NnlsPayload;
  token_occlusion: TokenOcclusionPayload;
  paraphrase_stability: ParaphraseStabilityPayload;
  symptom_importance: SymptomImportancePayload;
  contrastive_alignment: ContrastiveAlignmentPayload;
  evidence_consensus: EvidenceConsensusPayload;
  perturbation: PerturbationPayload;
  source_attribution: SourceAttributionPayload;
  counterfactual_retrieval: CounterfactualPayload;
}
```

### 1. `shapley`

```ts
interface ShapleyPayload {
  chunks: {
    chunk_id: string;
    title: string;
    shapley_value: number;
    standard_error: number;
    rank: number;
  }[];
  value_empty: number;
  value_full: number;
  efficiency_residual: number;
  max_standard_error: number;
  sample_count: number;
  seed: number;
  latency_ms: number;
}
```

### 2. `integrated_evidence`

```ts
interface IntegratedEvidencePayload {
  chunks: {
    chunk_id: string;
    title: string;
    entry_step: number;
    path_contribution: number;
    cumulative_contribution: number;
  }[];
  target_distance: number;
  completeness_residual: number;
  step_count: number;
  seed: null;
  latency_ms: number;
}
```

### 3. `nnls_decomposition`

```ts
interface NnlsPayload {
  chunks: {
    chunk_id: string;
    title: string;
    weight: number;
    normalized_weight: number;
  }[];
  residual_norm: number;
  seed: null;
  latency_ms: number;
}
```

### 4. `token_occlusion`

```ts
interface TokenOcclusionPayload {
  tokens: {
    position: number;
    token_text: string;
    grounding_score: number;
    is_grounded: boolean;
  }[];
  base_similarity: number;
  grounding_threshold: number;
  token_count: number;
  seed: null;
  latency_ms: number;
}
```

### 5. `paraphrase_stability`

```ts
interface ParaphraseStabilityPayload {
  paraphrases: {
    paraphrase_text: string;
    jaccard: number;
    kendall_tau: number;
    new_chunk_ids: string[];
  }[];
  retrieval_stability_score: number;
  mean_jaccard: number;
  mean_kendall_tau: number;
  paraphrase_count: number;
  seed: number;
  latency_ms: number;
}
```

### 6. `symptom_importance`

```ts
interface SymptomImportancePayload {
  weights: Record<string, number>;
  latency_ms: number;
  seed: null;
}
```

### 7. `contrastive_alignment`

```ts
interface ContrastiveAlignmentPayload {
  items: {
    chunk_id: string;
    alignment_score: number;
  }[];
  latency_ms: number;
  seed: null;
}
```

### 8. `evidence_consensus`

```ts
interface EvidenceConsensusPayload {
  score: number;
  status: string;
  latency_ms: number;
  seed: null;
}
```

### 9. `perturbation`

```ts
interface PerturbationPayload {
  attributions: {
    chunk_id: string;
    attribution_score: number;
  }[];
  ghost_count: number;
  latency_ms: number;
  seed: null;
}
```

### 10. `source_attribution`

```ts
interface SourceAttributionPayload {
  attributions: {
    chunk_id: string;
    source: string;
    attribution_score: number;
  }[];
  coverage_score: number;
  latency_ms: number;
  seed: null;
}
```

### 11. `counterfactual_retrieval`

```ts
interface CounterfactualPayload {
  memorization_flag: string;
  conclusion_similarity: number;
  latency_ms: number;
  seed: null;
}
```

### Routing Rule

| Route | `explainability` key |
|-------|---------------------|
| `"rag"` | Present with all 11 keys populated |
| `"direct"` | Omitted entirely |
| `"clarification"` | Omitted entirely |
| `"rag_no_results"` | Omitted entirely |

## Post-Refactor Layering

```mermaid
graph TD
    A[Adapters - api/server.py] --> B[Services - api/services/]
    B --> C[Domain Layer]
    B --> D[Repositories - api/repositories/]
    C --> E[Infrastructure - core/]
    D --> E
    subgraph Domain Layer
        C1[provenance/]
        C2[retrieval/]
        C3[agents/]
        C4[hypothesis/]
        C5[session/]
        C6[corpus/]
        C7[inference/]
    end
```

Four tiers, top to bottom:

1. **Adapters** — FastAPI route handlers in `api/server.py`. Each handler is ≤4 lines: receive request, delegate to a service, return the result.
2. **Services** — `api/services/` classes that orchestrate domain logic, translate domain exceptions into HTTP exceptions, and own the request lifecycle.
3. **Domain** — Pure business logic in `provenance/`, `retrieval/`, `agents/`, `hypothesis/`, `session/`, `corpus/`, `inference/`. No HTTP awareness.
4. **Infrastructure** — `core/` provides the DI container, settings, and shared text utilities. Domain modules depend downward into infrastructure only.

Dependency direction is strictly top-down. No layer may import from a layer above it.

## Composition Root

`src/diagnostic_rag/core/container.py` is the single composition root. It instantiates all shared components (engines, retrievers, attributors, agents, repositories, orchestrator) via `@cached_property` slots. No component is created at `__init__` time — everything is lazy.

The Container is the **only file exempt from layering rules**: it may import from any subpackage under `diagnostic_rag/`. Every other file in `core/` may only import within `core/`.

The process-wide instance lives in `server.py`:

```python
_container = Container()

def get_container() -> Container:
    return _container
```

All route handlers receive the container via `Depends(get_container)`. Tests construct `Container(overrides={"name": fake_instance})` to substitute expensive components without monkey-patching.

## Design Patterns Applied

- **Dependency Injection** — `core/container.py::Container`
- **Strategy** — `provenance/_protocol.py::ExplainabilityAttributor` Protocol + 11 concrete attributors
- **Facade** — `provenance/orchestrator.py::ExplainabilityOrchestrator`
- **Repository** — `api/repositories/trace_repository.py::TraceRepository`, `api/repositories/chat_history_repository.py::ChatHistoryRepository`
- **Service Layer** — `api/services/diagnose_service.py::DiagnoseService`, `session_service.py::SessionService`, `corpus_service.py::CorpusService`, `explain_service.py::ExplainService`, `health_service.py::HealthService`
- **Adapter** — FastAPI route handlers in `api/server.py` (≤4 lines each)

## Strict Mode

The codebase enforces a **no-fallback invariant**: every `try`/`except` must terminate abnormally — re-raise, call `sys.exit`, or raise `HTTPException`. Silent swallowing (`except Exception: pass`), empty-literal returns (`return None|[]|{}|""`), `or []`/`or {}`/`or ""` on clinical fields, and `dict.get(clinical_key, default)` are all forbidden.

The global exception handler in `server.py` catches any unhandled exception that escapes the service layer and returns structured JSON:

```python
@app.exception_handler(Exception)
async def _strict_mode_handler(request, exc):
    # HTTPException → pass through
    # All others → 500 with {component, error_class, message, path}
```

This guarantees that failures surface immediately rather than producing silently degraded clinical output. See `docs/coding-standards.md` for the five forbidden patterns enforced by AST tests.

## The Explainability Contract

The system produces exactly 11 explainability attributions per RAG-routed diagnosis. Each attributor conforms to the `ExplainabilityAttributor` Protocol defined in `provenance/_protocol.py`.

### 11-Key Schema

| Key | Description |
|-----|-------------|
| `shapley` | Shapley-value chunk importance via Monte Carlo sampling |
| `integrated_evidence` | Path-integral evidence accumulation |
| `nnls_decomposition` | Non-negative least squares embedding decomposition |
| `token_occlusion` | Per-token grounding via leave-one-out |
| `paraphrase_stability` | Retrieval stability across query paraphrases |
| `symptom_importance` | Symptom-weight attribution for the suspected diagnosis |
| `contrastive_alignment` | Chunk alignment between competing hypotheses |
| `evidence_consensus` | Agreement score across retrieved evidence |
| `perturbation` | Ghost-chunk perturbation attribution |
| `source_attribution` | Source-level coverage scoring |
| `counterfactual_retrieval` | Context-dependency memorization test |

### Orchestration

- The `ExplainabilityOrchestrator` facade runs all 11 attributors **sequentially** in canonical registry order (defined in `provenance/_registry.py::ATTRIBUTOR_NAMES`).
- Each attributor receives a frozen `AttributorContext` and returns a frozen `AttributorReport`.
- The orchestrator appends `latency_ms` and `seed` to each attributor's payload dict before returning, preserving byte-compatibility with the pre-refactor response shape.
- Any attributor failure raises `HTTPException(500)` with structured detail (`component`, `error_class`, `message`). No partial results are returned.

## Key Module Paths (Post-Refactor)

| Path | Purpose |
|------|---------|
| `api/schemas/` | Pydantic request/response models |
| `api/services/` | Service Layer classes |
| `api/repositories/` | State management (TraceRepository, ChatHistoryRepository) |
| `provenance/orchestrator.py` | Facade over 11 attributors |
| `provenance/_protocol.py` | Strategy protocol + frozen dataclasses |
| `provenance/_registry.py` | Canonical attributor ordering |
| `core/container.py` | DI composition root |
