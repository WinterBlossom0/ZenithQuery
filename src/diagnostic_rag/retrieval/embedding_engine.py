"""
Medical embedding engine.

Uses a pinned SentenceTransformer-compatible medical encoder from settings.
The same encoder instance is shared across:

1. Knowledge-base retrieval
2. Episodic case-memory retrieval

Supports 4-bit NF4 quantization via bitsandbytes for reduced VRAM.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import torch
from sentence_transformers import SentenceTransformer

from ..core.settings import settings

logger = logging.getLogger(__name__)


class EmbeddingEngine:
    """
    Production embedding engine using the configured medical encoder.

    This is the single source of truth for all embedding operations in the
    system. Both the knowledge retriever and episodic retriever share the
    same engine instance to ensure consistent vector spaces.

    Attributes:
        model_name: HuggingFace model identifier.
        model: Loaded SentenceTransformer instance.
        embedding_dim: Output dimension of the embedding vectors.

    Example:
        >>> engine = EmbeddingEngine()
        >>> embeddings = engine.encode(["chest pain with dyspnea"])
        >>> print(embeddings.shape)  # (1, 768)
    """

    def __init__(self, model_name: str | None = None) -> None:
        """
        Initialize the embedding engine.

        Args:
            model_name: Override model identifier. If None, uses the
                       configured setting.

        Raises:
            RuntimeError: If the model fails to load.
        """
        self.model_name = model_name or settings.embedding_model
        logger.info("Loading embedding model: %s", self.model_name)

        self.model = SentenceTransformer(
            self.model_name,
            trust_remote_code=True,
            device="cuda" if torch.cuda.is_available() else "cpu",
        )

        self.embedding_dim: int = int(
            self.model.get_sentence_embedding_dimension()
        )

        logger.info(
            "Embedding engine loaded: %s (dim=%d)",
            self.model_name,
            self.embedding_dim,
        )

    def encode(
        self,
        texts: list[str],
        normalize: bool = True,
        batch_size: int = 32,
        show_progress: bool = False,
    ) -> np.ndarray:
        """
        Encode texts into dense embedding vectors.

        Args:
            texts: List of text strings to embed.
            normalize: Whether to L2-normalize embeddings (required for
                      cosine similarity / inner product search).
            batch_size: Number of texts to process at once.
            show_progress: Whether to show a progress bar.

        Returns:
            Float32 numpy array of shape (len(texts), embedding_dim).

        Raises:
            ValueError: If texts is empty.
        """
        if not texts:
            raise ValueError("Cannot encode empty text list")

        embeddings = self.model.encode(
            texts,
            normalize_embeddings=normalize,
            show_progress_bar=show_progress,
            convert_to_numpy=True,
            batch_size=batch_size,
        ).astype(np.float32)

        return embeddings

    def encode_query(self, query: str) -> np.ndarray:
        """
        Encode a single query string.

        Convenience method for search queries. Always normalizes.

        Args:
            query: Search query text.

        Returns:
            Normalized embedding vector of shape (1, embedding_dim).
        """
        return self.encode([query], normalize=True)

    def encode_documents(
        self,
        documents: list[str],
        batch_size: int = 64,
    ) -> np.ndarray:
        """
        Encode a batch of documents for indexing.

        Uses larger batch sizes for throughput during index construction.

        Args:
            documents: Document texts to embed.
            batch_size: Batch size for encoding.

        Returns:
            Normalized embeddings of shape (len(documents), embedding_dim).
        """
        return self.encode(
            documents,
            normalize=True,
            batch_size=batch_size,
            show_progress=len(documents) > 100,
        )

    def similarity(self, query: np.ndarray, documents: np.ndarray) -> np.ndarray:
        """
        Compute cosine similarity between query and document embeddings.

        Since embeddings are L2-normalized, cosine similarity = inner product.

        Args:
            query: Query embedding of shape (1, dim) or (dim,).
            documents: Document embeddings of shape (n, dim).

        Returns:
            Similarity scores of shape (n,).
        """
        if query.ndim == 1:
            query = query.reshape(1, -1)
        return (query @ documents.T).flatten()

    def stats(self) -> dict[str, Any]:
        """Return engine statistics.

        Returns:
            Dict with model_name, embedding_dim, and max_seq_length.
        """
        return {
            "model_name": self.model_name,
            "embedding_dim": self.embedding_dim,
            "max_seq_length": getattr(self.model, "max_seq_length", "unknown"),
        }
