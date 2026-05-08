# Coding Standards

## 1. Google Docstring Format

Every public class, method, and function under `src/diagnostic_rag/` must have a Google-style docstring. Module-level docstrings are required on every `.py` file and must contain: a one-sentence purpose, invariants upheld, dependencies, and a short usage example.

### Structure

```python
def retrieve(query: str, top_k: int = 10) -> list[dict[str, Any]]:
    """Retrieve the top-k knowledge chunks for a clinical query.

    Args:
        query: The natural-language query string.
        top_k: Number of chunks to return. Must be >= 1.

    Returns:
        A list of dicts with keys `chunk_id`, `title`, `text`, `score`,
        ordered by descending relevance score.

    Raises:
        ValueError: If `top_k` < 1.
        RuntimeError: If the embedding engine is unreachable.

    Example:
        >>> chunks = retriever.retrieve("chest pain differential", top_k=5)
        >>> assert len(chunks) == 5
    """
```

### Rules

- **Args:** Required when the function accepts at least one parameter other than `self`/`cls`.
- **Returns:** Required when the function contains at least one `return` with a non-None value.
- **Raises:** Required when the function body lexically contains a `raise` statement. Document the exact exception class and the condition that triggers it.
- **Example:** Optional but encouraged for non-trivial public APIs.

### Enforcement

`tests/core/test_docstring_coverage.py::DocstringCoverageTest` walks every `.py` file under `src/diagnostic_rag/`, enumerates public `ast.ClassDef` and `ast.FunctionDef` nodes (name does not start with `_`), and asserts the presence of the required sections.

---

## 2. Naming Conventions

| Element | Convention | Example |
|---------|-----------|---------|
| Functions and methods | `snake_case` | `run_all`, `build_default_attributors` |
| Variables | `snake_case` | `query_id`, `top_k` |
| Classes | `PascalCase` | `DiagnoseService`, `AttributorContext` |
| Constants | `UPPER_CASE` | `ATTRIBUTOR_NAMES`, `CLINICAL_FIELDS` |
| Private symbols | `_prefix` | `_iter_py_files`, `_overrides` |
| Module-level "internal" | `_prefix` | `_protocol.py`, `_registry.py` |

---

## 3. The No-Fallback Rule

The system-wide invariant: every `try`/`except` in `src/diagnostic_rag/` must terminate abnormally. No exception handler may silently degrade a clinical response.

### Allowed terminations

Every `except` handler must do one of:

1. **Re-raise** — bare `raise` or `raise X from exc`
2. **`sys.exit(...)`** — process termination
3. **`raise HTTPException(...)`** — structured HTTP error

A `try/finally` block without any `except` clause is allowed (resource cleanup).

### Five forbidden patterns

| # | Pattern | Example |
|---|---------|---------|
| (a) | Bare `except:` | `except:` with no type annotation |
| (b) | `except Exception: pass` | Swallows the error silently |
| (c) | `except Exception: return <empty-literal>` | Returns `None`, `""`, `0`, `[]`, or `{}` |
| (d) | `LHS = ... or <empty-literal>` where LHS is a clinical field | `answer = result or ""` |
| (e) | `dict.get(key, default)` where `key` is a clinical field | `d.get("answer", None)` |

Clinical fields are defined in the `CLINICAL_FIELDS` frozenset (24 names including `answer`, `route`, `hypotheses`, `suspected`, `dangerous_mimic`, `evidence`, `knowledge_base`, `verification`, all 11 explainability keys, etc.).

### Correct alternatives

```python
# Instead of: answer = result or ""
# Do:
if not result:
    raise RuntimeError("agent: empty answer")
answer = result

# Instead of: d.get("answer", None)
# Do:
answer = d["answer"]  # KeyError propagates if missing

# Instead of: except Exception: return []
# Do:
except Exception as exc:
    raise RuntimeError(f"retrieval: {exc}") from exc
```

### Enforcement

`tests/provenance/test_strict_mode_invariants.py` contains two test classes that walk the entire `src/diagnostic_rag/` tree via AST:

- **`StrictModeInvariantTest`** — asserts every `ast.Try` node has at least one handler that terminates abnormally.
- **`FallbackPatternTest`** — flags all five forbidden patterns listed above.

Both tests fail with `<file>:<lineno>: <violation description>` messages.

---

## 4. Imports Within Layer

Dependencies flow downward only. The architecture has four tiers:

```
Adapters (api/server.py)
    → Services (api/services/)
        → Domain (provenance/, retrieval/, agents/, hypothesis/, session/, corpus/, inference/)
            → Infrastructure (core/)
```

### Layer rules

| Layer | May import from |
|-------|----------------|
| **Services** (`api/services/`) | `api/schemas/`, `api/repositories/`, `core/`, and all domain subpackages (`provenance/`, `retrieval/`, `agents/`, `hypothesis/`, `session/`, `corpus/`, `inference/`) |
| **Domain** (`provenance/`, `retrieval/`, `agents/`, `hypothesis/`, `session/`, `corpus/`, `inference/`) | Each other (peer imports) and `core/` — **never** `api/` |
| **Core** (all files except `container.py`) | Only within `core/` |
| **Core** (`container.py` only) | Any subpackage — this is the composition root exemption |

### Enforcement

`tests/core/test_layering.py::LayeringTest` walks every `.py` file under `src/diagnostic_rag/`, resolves each `ast.Import` and `ast.ImportFrom` target to an absolute dotted path, and checks it against the `LAYER_ALLOW_LIST`. Violations fail with:

```
<file>:<lineno>: <layer> may not import <imported_module>
```

---

## 5. Pattern-Name Conventions

Every class that implements a named design pattern must state the pattern in its class docstring. This makes the architecture self-documenting.

### Format

```python
class ExplainabilityOrchestrator:
    """Facade over the 11-attributor Strategy subsystem.

    Implements the Facade pattern — hides the eleven ExplainabilityAttributor
    strategies behind a single `run_all` entry point.
    """
```

### Required pattern declarations

| Pattern | Class(es) | File |
|---------|-----------|------|
| Dependency Injection | `Container` | `core/container.py` |
| Strategy | `ExplainabilityAttributor` Protocol + 11 concrete attributors | `provenance/_protocol.py` + each attributor |
| Facade | `ExplainabilityOrchestrator` | `provenance/orchestrator.py` |
| Repository | `TraceRepository`, `ChatHistoryRepository` | `api/repositories/` |
| Service Layer | `DiagnoseService`, `SessionService`, `CorpusService`, `ExplainService`, `HealthService` | `api/services/` |
| Adapter | FastAPI route handlers | `api/server.py` |

---

## 6. Error Response Shape

All unhandled exceptions that reach the FastAPI global exception handler produce a structured JSON response:

```json
{
  "detail": {
    "component": "shapley",
    "error_class": "RuntimeError",
    "message": "embedding engine timeout",
    "path": "/diagnose"
  }
}
```

**Status code:** 500

**Fields:**

- `component` — the subsystem that failed (attributor name, service name, or module name)
- `error_class` — the Python exception class name (`type(exc).__name__`)
- `message` — the string representation of the exception
- `path` — the request path that triggered the error

`HTTPException` instances raised by services or the orchestrator have their `detail` passed through directly (the global handler does not wrap them).

---

## 7. Testing Conventions

### Markers

| Marker | Purpose |
|--------|---------|
| `@pytest.mark.real_llm` | Tests that call a real LLM endpoint. Skipped when `SKIP_REAL_LLM=1` is set. |

### AST enforcement tests

These tests use `ast.walk` to statically verify code invariants across the entire `src/diagnostic_rag/` tree:

| Test file | Test class | What it enforces |
|-----------|-----------|-----------------|
| `tests/provenance/test_strict_mode_invariants.py` | `StrictModeInvariantTest` | Every `try/except` terminates abnormally |
| `tests/provenance/test_strict_mode_invariants.py` | `FallbackPatternTest` | No forbidden fallback patterns |
| `tests/core/test_layering.py` | `LayeringTest` | Import discipline across layers |
| `tests/api/test_legacy_removal.py` | `LegacyRemovalTest` | No `_get_*` functions, no legacy globals, no `lru_cache` in `server.py` |
| `tests/core/test_docstring_coverage.py` | `DocstringCoverageTest` | Google docstrings on all public symbols |

### Integration test rules

- No mock LLMs for integration tests. Use real components or skip with `@pytest.mark.real_llm`.
- Set `SKIP_REAL_LLM=1` in CI environments where model endpoints are unavailable.
- Unit tests use `Container(overrides={...})` to inject fakes — no `unittest.mock.patch` on module-level symbols.

### Running the suite

```bash
# Full suite
pytest tests/ -v

# AST invariant checks only
pytest tests/provenance/test_strict_mode_invariants.py tests/core/test_layering.py tests/api/test_legacy_removal.py -v

# Skip real LLM tests
SKIP_REAL_LLM=1 pytest tests/ -v
```
