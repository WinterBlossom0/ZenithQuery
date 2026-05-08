"""
Centralized configuration for the DiagnosticRAG system.

The runtime is intentionally strict: no model fallback routes are allowed.
If required model metadata is missing, startup should fail early.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


ROOT_DIR = Path(__file__).resolve().parent.parent.parent.parent
load_dotenv(ROOT_DIR / ".env")


def _bool_env(name: str, default: bool) -> bool:
    """Parse a boolean environment variable."""
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _float_env(name: str, default: float) -> float:
    """Parse a float environment variable."""
    raw = os.getenv(name)
    if raw is None:
        return default
    return float(raw)


def _required_non_empty(name: str, value: str) -> str:
    """Validate mandatory non-empty string values."""
    if not value or not value.strip():
        raise ValueError(f"Missing required configuration: {name}")
    return value.strip()


def _get_env_or_die(name: str) -> str:
    raw = os.getenv(name)
    if raw is None:
        raise ValueError(f"Missing required environment variable: {name}")
    return raw


@dataclass(frozen=True)
class Settings:
    """Immutable system settings loaded from environment variables.

    All fields have sensible defaults and can be overridden via
    environment variables or a ``.env`` file at the project root.
    The dataclass is frozen to prevent accidental mutation after
    construction.
    """

    root_dir: Path = ROOT_DIR

    # Data and persistence
    data_path: Path = Path(os.getenv("CORPUS_PATH", str(ROOT_DIR / "data" / "pubmed_corpus.jsonl")))
    benchmark_path: Path = Path(os.getenv("BENCHMARK_PATH", str(ROOT_DIR / "data" / "benchmark_questions.json")))
    checkpoint_dir: Path = Path(os.getenv("CHECKPOINT_DIR", str(ROOT_DIR / "checkpoints")))
    sessions_db_path: Path = Path(os.getenv("SESSIONS_DB_PATH", str(ROOT_DIR / "data" / "sessions.db")))
    episodic_index_dir: Path = Path(os.getenv("EPISODIC_INDEX_DIR", str(ROOT_DIR / "data" / "episodic_index")))
    knowledge_index_dir: Path = Path(os.getenv("KNOWLEDGE_INDEX_DIR", str(ROOT_DIR / "data" / "knowledge_index")))

    # Embedding model (April 2026 SOTA medical encoder)
    # NeuML/pubmedbert-base-embeddings - trained on PubMed title-abstract pairs
    # Outperforms all general-purpose models on medical benchmarks (95.62% avg)
    embedding_model: str = os.getenv("EMBEDDING_MODEL", "NeuML/pubmedbert-base-embeddings")
    embedding_dim: int = int(os.getenv("EMBEDDING_DIM", "768"))

    # LLM model (Qwen3.5-9B via HuggingFace Transformers + bitsandbytes NF4)
    # Qwen3.5-9B: 9B params, Gated DeltaNet + sparse MoE, 262K native context
    # Post-trained (instruction + RL). NF4 4-bit ~5-6GB VRAM.
    llm_model_profile: str = os.getenv("LLM_MODEL_PROFILE", "Qwen3.5-9B")
    llm_model_path: str = os.getenv("LLM_MODEL_PATH", str(ROOT_DIR / "models" / "Qwen3.5-9B"))
    llm_model_hf_id: str = os.getenv("LLM_MODEL_HF_ID", "Qwen/Qwen3.5-9B")
    llm_model_context_tokens: int = int(os.getenv("LLM_MODEL_CONTEXT_TOKENS", "32768"))

    # Runtime budget
    gpu_layers: int = int(os.getenv("GPU_LAYERS", "-1"))
    context_length: int = int(os.getenv("CONTEXT_LENGTH", "65536"))
    max_tokens: int = int(os.getenv("MAX_TOKENS"))

    # TurboQuant settings
    turbo_quant_bits: float = _float_env("TURBO_QUANT_BITS", 3.5)
    turbo_quant_enabled: bool = _bool_env("TURBO_QUANT_ENABLED", True)
    turbo_quant_source: str = os.getenv(
        "TURBO_QUANT_SOURCE",
        "google-research/turboquant-arxiv-2504.19874",
    )

    # Retrieval settings
    top_k: int = int(os.getenv("DEFAULT_TOP_K", "8"))
    episodic_top_k: int = int(os.getenv("EPISODIC_TOP_K", "3"))
    memory_state_dim: int = int(os.getenv("MEMORY_STATE_DIM", "2048"))
    
    # Counterfactual retrieval testing (for memorization detection)
    # Retrieves top_k * multiplier chunks; uses [0:top_k] for normal, [-top_k:] for degraded
    counterfactual_multiplier: int = int(os.getenv("COUNTERFACTUAL_MULTIPLIER", "4"))

    # Optional Hugging Face auth (for rate limits/private mirrors only)
    hf_token: str | None = os.getenv("HF_TOKEN") or None

    # Corpus updates
    allow_pubmed_download: bool = _bool_env("DOWNLOAD_PUBMED", False)
    pubmed_email: str | None = os.getenv("PUBMED_EMAIL")

    # API
    cors_origins: tuple[str, ...] = tuple(
        origin.strip()
        for origin in os.getenv(
            "CORS_ORIGINS",
            "http://localhost:5173,http://127.0.0.1:5173,http://localhost:3000",
        ).split(",")
        if origin.strip()
    )


settings = Settings()

# Strict startup validation: fail fast instead of silently falling back.
_required_non_empty("LLM_MODEL_PROFILE", settings.llm_model_profile)
_required_non_empty("LLM_MODEL_HF_ID", settings.llm_model_hf_id)

# Ensure critical directories exist.
settings.checkpoint_dir.mkdir(parents=True, exist_ok=True)
settings.sessions_db_path.parent.mkdir(parents=True, exist_ok=True)
settings.episodic_index_dir.mkdir(parents=True, exist_ok=True)
settings.knowledge_index_dir.mkdir(parents=True, exist_ok=True)
