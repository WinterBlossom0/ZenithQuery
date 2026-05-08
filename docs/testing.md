# Testing

Run the full backend suite:

```bash
python -m pytest tests -v
```

Focus tests:

- `tests/test_patient_session.py`
- `tests/test_hypothesis_engine.py`
- `tests/test_turbo_quant.py`

Add integration coverage under:

- `tests/api/`
- `tests/provenance/`
- `tests/retrieval/`
- `tests/session/`

## Real-LLM marker (`@pytest.mark.real_llm`)

Tests that exercise the real `LLMEngine` (Mistral-7B-Instruct-v0.3) or the real
`EmbeddingEngine` (NeuML/pubmedbert-base-embeddings) are decorated with
`@pytest.mark.real_llm`.

**Default behaviour:** the marker is enabled — running `pytest tests/` executes
all real-LLM tests. This ensures CI and local development always validate
against the actual models.

**Opt-out:** set the environment variable `SKIP_REAL_LLM=1` to skip these tests
on machines without a GPU or without the model weights downloaded:

```bash
SKIP_REAL_LLM=1 python -m pytest tests -v
```

The marker is registered in `tests/conftest.py` (via `pytest_configure`) and in
`pytest.ini` so that pytest does not emit an "unknown marker" warning.
