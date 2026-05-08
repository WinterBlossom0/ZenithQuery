"""Provenance-linked source attribution for answer verification.

Provides the 11-attributor explainability suite orchestrated by the
``ExplainabilityOrchestrator`` Facade. Each attributor implements the
``ExplainabilityAttributor`` Strategy protocol defined in ``_protocol.py``.

Invariants:
    * The canonical attributor ordering is defined in ``_registry.py``.
    * All attributors conform structurally to the Strategy protocol.

Dependencies:
    * diagnostic_rag.retrieval.embedding_engine — shared encoder.
    * diagnostic_rag.inference.llm_engine — shared LLM.
    * diagnostic_rag.hypothesis.competing_engine — hypothesis generation.

Example:
    >>> from diagnostic_rag.provenance.orchestrator import ExplainabilityOrchestrator
    >>> orch = ExplainabilityOrchestrator(attributors, record, logger)
    >>> payloads, latencies = orch.run_all(context)
"""
