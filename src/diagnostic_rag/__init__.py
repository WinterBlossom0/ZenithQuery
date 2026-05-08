"""
DiagnosticRAG — Production-Grade Diagnostic Retrieval-Augmented Generation System.

Architecture:
    - Non-gated MoE GGUF LLM profile via llama-cpp-python
    - BioClinical ModernBERT (SOTA medical encoder, 8192 token context)
    - Dual retrieval: medical knowledge base + episodic case memory
    - Competing hypothesis engine (suspected diagnosis vs dangerous mimic)
    - SQLite patient session profiles with auto-updating structured data
    - Provenance-linked source attribution (exact sentence + guideline context)

Design Principles:
    - Zero fallbacks: every component uses pinned config or raises an error
    - Zero agents: pure local retrieval engine
    - Zero fine-tuning: no labeled data required
    - Zero cloud dependencies: runs entirely on a single 16GB GPU
    - Self-improving: completed cases embed into episodic memory for future priors
"""

__version__ = "1.0.0"
__author__ = "DiagnosticRAG Team"
