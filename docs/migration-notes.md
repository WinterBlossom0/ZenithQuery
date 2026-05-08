# Migration Notes — Architecture Refactor

## Overview

This document covers the 12-phase strangler migration that converted a monolithic `server.py` (~900 lines) into a layered architecture with thin FastAPI adapters, a service layer, a DI container, and protocol-based explainability.

The migration was designed so that `pytest tests/` stayed green at every commit. New code was added beside the old (strangler pattern), then legacy code was removed once the new paths were fully wired.

## HTTP Contract

**The HTTP request and response JSON shapes are byte-identical before and after the refactor.** No client-facing changes were made. The 11 explainability keys, their payloads, `latency_ms`, and `seed` fields are all preserved exactly.

If you consume the API, nothing changes for you.

## What Was Removed

### Module-Level `_get_*` Functions

All 19 `_get_*` functions were removed from `server.py`:

- `_get_embedding_engine`
- `_get_knowledge_retriever`
- `_get_episodic_retriever`
- `_get_hypothesis_engine`
- `_get_llm_engine`
- `_get_source_linker`
- `_get_attributor`
- `_get_factoid_verifier`
- `_get_shapley_attributor`
- `_get_integrated_evidence_attributor`
- `_get_nnls_decomposer`
- `_get_token_occlusion_attributor`
- `_get_paraphrase_stability_analyzer`
- `_get_session_manager`
- `_get_router_agent`
- `_get_symptom_explainer`
- `_get_main_agent`
- `_get_memory_agent`
- `_get_counterfactual_retriever`

These are replaced by `Container` cached properties (see below).

### Module-Level Globals

| Removed Symbol | Replacement |
|----------------|-------------|
| `TRACE_STORE` dict | `TraceRepository` (in `api/repositories/`) |
| `CHAT_HISTORY` dict | `ChatHistoryRepository` (in `api/repositories/`) |
| `_main_agent` singleton | `container.main_agent` cached property |
| `_memory_agent` singleton | `container.memory_agent` cached property |
| `_ROUTER_AGENT` singleton | `container.router_agent` cached property |
| `_SYMPTOM_EXPLAINER` singleton | `container.symptom_importance_explainer` cached property |
| `from functools import lru_cache` | No longer needed |

### Inline Explainability Suite

The `_run_explainability_suite` function (~250 lines) was removed from `server.py`. It is replaced by:

```python
container.explainability_orchestrator.run_all(context)
```

The `ExplainabilityOrchestrator` facade lives in `provenance/orchestrator.py`.

## What Was Added

### New Packages

| Package | Purpose |
|---------|---------|
| `api/schemas/` | Pydantic request/response models (`diagnose.py`, `explain.py`, `session.py`, `corpus.py`, `health.py`, `explainability.py`) |
| `api/services/` | Service Layer classes (`DiagnoseService`, `SessionService`, `CorpusService`, `ExplainService`, `HealthService`) |
| `api/repositories/` | State management (`TraceRepository`, `ChatHistoryRepository`) |

### New Provenance Modules

| Module | Purpose |
|--------|---------|
| `provenance/_protocol.py` | `ExplainabilityAttributor` Protocol + `AttributorContext` / `AttributorReport` frozen dataclasses |
| `provenance/_registry.py` | `ATTRIBUTOR_NAMES` tuple + `build_default_attributors()` factory |
| `provenance/orchestrator.py` | `ExplainabilityOrchestrator` facade — runs all 11 attributors, handles timing, logging, and error propagation |

### New Core Module

| Module | Purpose |
|--------|---------|
| `core/container.py` | DI Container with 22 `@cached_property` slots and an `overrides` dict for testing |

## Migration Steps (Summary)

| Step | Description |
|------|-------------|
| 1 | Attributor Protocol + Registry + 11 `run(context)` adapters |
| 2 | ExplainabilityOrchestrator facade |
| 3 | DI Container (coexists with legacy getters) |
| 4 | Pydantic schemas + repositories (strangler) |
| 5 | Extract services (smallest first) |
| 6 | Remove `_run_explainability_suite` body |
| 7 | Remove all legacy getters and globals |
| 8 | AST enforcement tests |
| 9 | Sweep remaining fallback violations |
| 10 | Documentation |
| 11 | Google-docstring coverage pass |
| 12 | Final verification |

## For Test Authors

- Use `Container(overrides={"component_name": fake})` to inject test doubles without monkey-patching.
- Access trace state via `container.trace_repository` (not the removed `TRACE_STORE` global).
- Access chat history via `container.chat_history_repository` (not the removed `CHAT_HISTORY` global).
- Import request/response models from `diagnostic_rag.api.schemas.*`. Backward-compat re-exports from `server.py` still work but prefer the canonical path.

Example:

```python
from diagnostic_rag.core.container import Container
from diagnostic_rag.api.schemas.diagnose import DiagnoseRequest

fake_llm = FakeLLMEngine()
container = Container(overrides={"llm_engine": fake_llm})
service = DiagnoseService(container)
```

## Design Patterns Applied

| Pattern | Location |
|---------|----------|
| Strategy (Protocol) | `provenance/_protocol.py` — `ExplainabilityAttributor` |
| Facade | `provenance/orchestrator.py` — `ExplainabilityOrchestrator` |
| Dependency Injection | `core/container.py` — `Container` |
| Repository | `api/repositories/` — `TraceRepository`, `ChatHistoryRepository` |
| Service Layer | `api/services/` — all five service classes |

## Strict Mode (No-Fallback Rule)

Every `try`/`except` in `src/diagnostic_rag/` must terminate abnormally: re-raise, `sys.exit`, or `raise HTTPException`. The following patterns are forbidden:

- Bare `except:` with no re-raise
- `except Exception: pass`
- `except Exception: return None|[]|{}|""`
- `LHS = ... or []` / `or {}` / `or ""` on clinical fields
- `dict.get(clinical_key, default)` on clinical fields

This is enforced by AST tests in `tests/provenance/test_strict_mode_invariants.py`.
