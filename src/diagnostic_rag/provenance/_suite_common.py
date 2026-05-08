"""
Shared helpers for the training-free explainability attributor suite.

These utilities are consumed by all five new attributors:
- Shapley_Attributor
- Integrated_Evidence_Attributor
- NNLS_Decomposer
- Token_Occlusion_Attributor
- Paraphrase_Stability_Analyzer
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np


def build_context_repr(chunks: list[dict], cap_chars: int = 8192) -> str:
    """Concatenate chunk texts in retrieval order, truncated at *cap_chars*.

    This implements the T(S) context-synthesizer value function shared by
    Shapley, Integrated-Evidence, and Token-Occlusion attributors.

    Args:
        chunks: List of chunk dicts, each containing at least a ``"text"`` key.
        cap_chars: Maximum character length of the returned string.

    Returns:
        Concatenated text truncated to *cap_chars* characters, or ``""`` if
        *chunks* is empty.
    """
    if not chunks:
        return ""

    parts: list[str] = []
    total = 0
    for chunk in chunks:
        text = chunk["text"]
        remaining = cap_chars - total
        if remaining <= 0:
            break
        if len(text) > remaining:
            parts.append(text[:remaining])
            break
        parts.append(text)
        total += len(text)

    return "".join(parts)


def _safe_encode(embedding_engine: Any, text: str) -> np.ndarray:
    """Encode *text* via the shared embedding engine and flatten to 1-D.

    Calls ``embedding_engine.encode_query(text)`` which returns shape
    ``(1, dim)`` and flattens the result to ``(dim,)``.

    Args:
        embedding_engine: An ``EmbeddingEngine`` instance with an
            ``encode_query`` method.
        text: The text to encode.

    Returns:
        A 1-D numpy array of shape ``(dim,)``.
    """
    embedding = embedding_engine.encode_query(text)
    return embedding.flatten()


def _timed(fn: Any) -> tuple[Any, float]:
    """Call *fn()* and measure wall-clock latency in milliseconds.

    Args:
        fn: A zero-argument callable to execute.

    Returns:
        A tuple ``(result, latency_ms)`` where *latency_ms* is the
        elapsed wall-clock time in milliseconds.
    """
    t0 = time.perf_counter()
    result = fn()
    t1 = time.perf_counter()
    latency_ms = (t1 - t0) * 1000.0
    return result, latency_ms
