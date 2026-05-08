"""
Model download utility for the DiagnosticRAG runtime.

Downloads:
1) BioClinical ModernBERT encoder
2) Non-gated MoE GGUF LLM weights pinned in settings
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)


def download_embedding_model(model_name: str) -> None:
    """Download and validate the embedding model."""
    logger.info("=" * 72)
    logger.info("Downloading embedding model: %s", model_name)
    logger.info("=" * 72)

    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_name, trust_remote_code=True)
    dim = model.get_sentence_embedding_dimension()
    logger.info("Embedding model loaded (dim=%d)", dim)
    sample = model.encode(["acute chest pain radiating to back"])
    logger.info("Validation embedding shape: %s", sample.shape)


def download_llm_model(
    hf_id: str,
    output_path: str,
    gguf_filename: str,
    hf_token: str | None = None,
) -> None:
    """Download pinned GGUF weights with strict no-fallback behavior."""
    from huggingface_hub import hf_hub_download

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)

    logger.info("=" * 72)
    logger.info("Downloading LLM model from: %s", hf_id)
    logger.info("GGUF filename: %s", gguf_filename)
    logger.info("Output path: %s", output)
    logger.info("=" * 72)

    if output.exists() and output.stat().st_size > 0:
        size_gb = output.stat().st_size / (1024 ** 3)
        logger.info("LLM model already present: %s (%.2f GB)", output, size_gb)
        return

    try:
        downloaded = hf_hub_download(
            repo_id=hf_id,
            filename=gguf_filename,
            local_dir=str(output.parent),
            token=hf_token,
            resume_download=True,
        )
    except Exception as exc:
        logger.error(
            "Pinned model download failed for %s (%s). No fallback path is allowed.",
            hf_id,
            exc,
        )
        sys.exit(1)

    logger.info("LLM model downloaded: %s", downloaded)


def main() -> None:
    parser = argparse.ArgumentParser(description="Download DiagnosticRAG models")
    parser.add_argument("--embedding-only", action="store_true", help="Download only the embedding model")
    parser.add_argument("--llm-only", action="store_true", help="Download only the LLM model")
    args = parser.parse_args()

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent.parent))
    from src.diagnostic_rag.core.settings import settings

    if not args.llm_only:
        download_embedding_model(settings.embedding_model)

    if not args.embedding_only:
        download_llm_model(
            hf_id=settings.llm_model_hf_id,
            output_path=settings.llm_model_path,
            gguf_filename=settings.llm_model_gguf_filename,
            hf_token=settings.hf_token,
        )

    logger.info("\nAll requested model downloads completed.")


if __name__ == "__main__":
    main()
