"""
Knowledge Retriever — Medical knowledge base retrieval layer.

This is the first of two retrieval layers. It indexes medical guidelines,
PubMed papers, and clinical protocols using BioClinical ModernBERT embeddings
stored in a TurboQuant index (turbovec - based on Google's TurboQuant algorithm).

Hybrid search: dense BioClinical ModernBERT embeddings + BM25-style keyword
overlap scoring, combined with reciprocal rank fusion.
"""

from __future__ import annotations

import logging
import math
from dataclasses import asdict
from typing import Any

import numpy as np
from turbovec import TurboQuantIndex

from ..core.settings import settings
from ..core.text_ops import tokenize_words
from ..corpus.document_loader import Chunk, MedicalDocument, chunk_documents, load_corpus
from .embedding_engine import EmbeddingEngine

logger = logging.getLogger(__name__)

class KnowledgeRetriever:
    """
    Medical knowledge base retrieval using BioClinical ModernBERT + TurboQuant (turbovec).

    Indexes all medical literature (guidelines, PubMed papers, clinical protocols)
    and provides hybrid dense+keyword retrieval. This is the primary retrieval
    layer for evidence-based diagnostic reasoning.

    Attributes:
        embedding_engine: Shared BioClinical ModernBERT encoder.
        documents: Loaded medical documents.
        chunks: Document chunks for retrieval.
        embeddings: Pre-computed chunk embeddings.
        index: TurboQuantIndex (turbovec) - 16x compression vs float32.
    """

    def __init__(
        self,
        embedding_engine: EmbeddingEngine,
        corpus_path: Any = None,
    ) -> None:
        """
        Initialize the knowledge retriever.

        Loads corpus, chunks documents, embeds them, and builds TurboQuant index.

        Args:
            embedding_engine: Shared embedding engine instance.
            corpus_path: Override corpus path. Defaults to settings.data_path.
        """
        self.embedding_engine = embedding_engine
        self.documents = load_corpus(corpus_path)
        self.chunks = chunk_documents(self.documents)

        logger.info("Encoding %d chunks with BioClinical ModernBERT...", len(self.chunks))
        texts = [self._chunk_text(c) for c in self.chunks]
        self.embeddings = self.embedding_engine.encode_documents(texts)

        # Build TurboQuant index (16x compression vs float32)
        dim = self.embeddings.shape[1]
        self.index = TurboQuantIndex(dim=dim, bit_width=4)
        self.index.add(self.embeddings)
        logger.info(
            "Knowledge index built: %d chunks, %d-dim embeddings (TurboQuant 4-bit)",
            len(self.chunks),
            dim,
        )

    @property
    def embedding_dim(self) -> int:
        """Dimension of the embedding vectors."""
        return int(self.embeddings.shape[1])

    def search(
        self,
        query: str,
        top_k: int | None = None,
        use_hybrid: bool = True,
    ) -> list[dict[str, Any]]:
        """Perform hybrid dense + keyword search over the knowledge base.

        Over-retrieves with dense BioClinical ModernBERT embeddings via
        TurboQuant index, then re-ranks using reciprocal rank fusion (RRF)
        combining dense similarity and BM25-style keyword overlap scores.

        Args:
            query: Natural-language clinical query.
            top_k: Number of results to return. Defaults to settings.top_k.
            use_hybrid: Whether to apply keyword re-ranking. If False, uses
                dense scores only.

        Returns:
            List of result dicts with keys: chunk_id, doc_id, title, text,
            source, pmid, order, is_full_text, score, rank.
        """
        # [RETRIEVAL] Hybrid dense+keyword search using BioClinical embeddings + TurboQuant index.
        # | AFFECTS: Evidence passed to Main Agent, discriminative ranking, verification scoring.
        # | NOTE: Dense over-retrieves (top_k*3) then re-ranks with RRF (reciprocal rank fusion).
        #   Hybrid ensures both semantic match (dense) and keyword relevance (BM25-style) scored.
        k = max(1, min(top_k or settings.top_k, len(self.chunks)))

        # Dense retrieval
        query_embedding = self.embedding_engine.encode_query(query)
        dense_k = min(k * 3, len(self.chunks))  # Over-retrieve for re-ranking
        scores, indices = self.index.search(query_embedding, k=dense_k)

        # Build initial results from dense search
        dense_results = []
        for idx, score in zip(indices[0].tolist(), scores[0].tolist()):
            if idx < 0:
                continue
            chunk = self.chunks[idx]
            result = asdict(chunk)
            result["dense_score"] = float(score)
            result["chunk_index"] = idx
            dense_results.append(result)

        if use_hybrid and dense_results:
            # Compute keyword overlap scores
            for result in dense_results:
                result["keyword_score"] = _keyword_overlap_score(
                    query, result["text"]
                )

            # Reciprocal Rank Fusion
            # Sort by dense score for dense rank
            dense_results.sort(key=lambda r: r["dense_score"], reverse=True)
            for rank, result in enumerate(dense_results):
                result["dense_rank"] = rank + 1

            # Sort by keyword score for keyword rank
            dense_results.sort(key=lambda r: r["keyword_score"], reverse=True)
            for rank, result in enumerate(dense_results):
                result["keyword_rank"] = rank + 1

            # RRF score = sum(1 / (k + rank)) across modalities
            rrf_k = 60  # Standard RRF constant
            for result in dense_results:
                result["score"] = (
                    1.0 / (rrf_k + result["dense_rank"])
                    + 1.0 / (rrf_k + result["keyword_rank"])
                )

            # Sort by fused score
            dense_results.sort(key=lambda r: r["score"], reverse=True)
        else:
            for result in dense_results:
                result["score"] = result["dense_score"]

        # Take top_k and assign final ranks
        final_results = dense_results[:k]
        for rank, result in enumerate(final_results, start=1):
            result["rank"] = rank
            result["score"] = round(result["score"], 6)
            # Clean up internal keys
            for internal_key in ["dense_score", "keyword_score", "dense_rank", "keyword_rank", "chunk_index"]:
                result.pop(internal_key, None)

        return final_results

    def search_with_counterfactual(
        self,
        query: str,
        top_k: int | None = None,
        multiplier: int | None = None,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """
        Retrieve chunks for counterfactual memorization testing.
        
        Returns two sets:
          1. Normal chunks: ranks [0:top_k]
          2. Degraded chunks: ranks [top_k*multiplier-top_k:top_k*multiplier]
        
        This allows re-running diagnosis with deliberately degraded retrieval
        to detect if the model memorizes vs. grounds in context.
        
        Args:
            query: Search query text.
            top_k: User-configured top_k. Defaults to settings.top_k.
            multiplier: Expansion multiplier. Defaults to settings.counterfactual_multiplier.
        
        Returns:
            (normal_chunks, degraded_chunks) tuple, each a list of result dicts.
        
        Example:
            normal, degraded = retriever.search_with_counterfactual(
                "chest pain with dyspnea",
                top_k=8,
                multiplier=4
            )
            # normal = chunks [0:8]
            # degraded = chunks [24:32]
        """
        user_top_k = max(1, min(top_k or settings.top_k, len(self.chunks)))
        expand_multiplier = multiplier or settings.counterfactual_multiplier
        expanded_k = user_top_k * expand_multiplier
        
        # Retrieve all chunks up to expanded_k
        all_chunks = self.search(query, top_k=expanded_k, use_hybrid=True)
        
        # Split into normal and degraded sets
        normal_chunks = all_chunks[:user_top_k]
        degraded_chunks = all_chunks[-user_top_k:]  # Last top_k chunks
        
        logger.info(
            "Counterfactual retrieval: user_top_k=%d, expanded=%d, "
            "normal=[0:%d], degraded=[%d:%d]",
            user_top_k,
            expanded_k,
            user_top_k,
            len(all_chunks) - user_top_k,
            len(all_chunks),
        )
        
        return normal_chunks, degraded_chunks

    def embed_chunks(self, chunks: list[dict[str, Any]]) -> np.ndarray:
        """Embed a list of chunk dicts using the shared embedding engine.

        Args:
            chunks: List of chunk dicts with 'title' and 'text' keys.

        Returns:
            Normalized embeddings of shape (len(chunks), embedding_dim).
        """
        texts = [f"{c['title']}\n{c['text']}" for c in chunks]
        return self.embedding_engine.encode(texts)

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        """Embed arbitrary text strings using the shared embedding engine.

        Args:
            texts: List of text strings to embed.

        Returns:
            Normalized embeddings of shape (len(texts), embedding_dim).
        """
        return self.embedding_engine.encode(texts)

    def build_index(self, documents: list[MedicalDocument]) -> None:
        """Rebuild the TurboQuant index from a new set of documents.

        Replaces the current corpus, re-chunks, re-embeds, and constructs
        a fresh 4-bit TurboQuant index.

        Args:
            documents: New list of medical documents to index.
        """
        self.documents = documents
        self.chunks = chunk_documents(documents)
        texts = [self._chunk_text(c) for c in self.chunks]
        self.embeddings = self.embedding_engine.encode_documents(texts)
        dim = self.embeddings.shape[1]
        self.index = TurboQuantIndex(dim=dim, bit_width=4)
        self.index.add(self.embeddings)
        logger.info("Knowledge index rebuilt: %d chunks (TurboQuant)", len(self.chunks))

    def _chunk_text(self, chunk: Chunk) -> str:
        """Build searchable text from a chunk."""
        return f"{chunk.title}\n{chunk.text}"

    def stats(self) -> dict[str, Any]:
        """Return retriever statistics.

        Returns:
            Dict with document count, chunk count, embedding dimension,
            index type, and compression ratio.
        """
        return {
            "documents": len(self.documents),
            "chunks": len(self.chunks),
            "embedding_dim": self.embedding_dim,
            "index_type": "TurboQuant (turbovec)",
            "compression": "16x (4-bit)",
        }


# ─── Keyword Overlap Scoring ─────────────────────────────────────────────────


def _extract_terms(text: str) -> set[str]:
    """Extract searchable terms from text."""
    return {token for token in tokenize_words(text, min_len=4)}


def _keyword_overlap_score(query: str, text: str) -> float:
    """
    Compute BM25-inspired keyword overlap score.

    Args:
        query: Search query.
        text: Document text.

    Returns:
        Score based on term overlap normalized by query length.
    """
    q_terms = _extract_terms(query)
    if not q_terms:
        return 0.0
    t_terms = _extract_terms(text)
    overlap = len(q_terms & t_terms)
    return overlap / math.sqrt(len(q_terms))
