"""Production contract tests for strict local DiagnosticRAG behavior."""

from __future__ import annotations

import importlib

import pytest


def test_settings_default_to_non_gated_profile():
    settings_module = importlib.import_module("src.diagnostic_rag.core.settings")
    # Check it's Qwen3.6 (Apache 2.0, April 2026)
    assert "qwen" in settings_module.settings.llm_model_hf_id.lower()
    # Check it's using GGUF
    assert settings_module.settings.llm_model_gguf_filename.endswith(".gguf")
    # Check active params is under 7B (MoE with 3B active)
    assert settings_module.settings.llm_model_active_params_b <= 7


def test_settings_fail_when_required_llm_config_missing(monkeypatch):
    monkeypatch.setenv("LLM_MODEL_PROFILE", "")
    module = importlib.import_module("src.diagnostic_rag.core.settings")
    with pytest.raises(ValueError, match="Missing required configuration"):
        importlib.reload(module)


def test_full_attribution_requires_regen_callable():
    from src.diagnostic_rag.provenance.perturbation_attribution import PerturbationAttributor

    class DummyEmbedding:
        def encode(self, texts):
            # Minimal shape-compatible fake embeddings.
            import numpy as np

            return np.ones((len(texts), 4), dtype=np.float32)

    attributor = PerturbationAttributor(embedding_engine=DummyEmbedding())

    with pytest.raises(ValueError, match="llm_generate_fn is required"):
        attributor.attribute_full(
            answer="Likely diagnosis is x.",
            passages=[{"chunk_id": "a1", "text": "doc text"}],
            query="symptoms",
            llm_generate_fn=None,
        )
