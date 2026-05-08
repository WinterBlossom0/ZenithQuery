"""Container — Dependency Injection composition root.

The ``Container`` class lazily instantiates and memoizes every shared
component (engines, retrievers, attributors, agents, orchestrator,
repositories). It is the single entry point for all component access
across the application and the only file in ``core/`` that is permitted
to import from other subpackages.

Tests construct ``Container(overrides={"name": fake_instance})`` to
substitute expensive components (``LLMEngine``, ``EmbeddingEngine``,
``KnowledgeRetriever``) with lightweight fakes without monkey-patching
module-level symbols.

Invariants:
    * No component is instantiated at ``__init__`` time (Req 6.7).
    * Each ``@cached_property`` returns the same instance on repeated
      access within a single Container (Req 6.2).
    * Overrides take precedence over real instantiation and are
      checked on every property access before ``cached_property`` fires
      (Req 6.3).
    * Component initialization failures propagate unchanged — no
      try/except wrapping, no silent fallback (Req 6.6).

Dependencies:
    * Every subpackage under ``diagnostic_rag/`` — the Container is the
      composition root and Req 14.4 grants this file the explicit
      exemption to import from any subpackage.

Example:
    >>> container = Container()
    >>> engine = container.embedding_engine          # real EmbeddingEngine
    >>> fake = object()
    >>> test_container = Container(overrides={"embedding_engine": fake})
    >>> assert test_container.embedding_engine is fake
"""

from __future__ import annotations

import logging
from functools import cached_property
from typing import Any

# Composition-root exception to Req 14.4: this file may import from any
# subpackage of diagnostic_rag/. Every other file in core/ may only import
# within core/.
from ..agents.main_agent import MainAgent
from ..agents.memory_agent import MemoryAgent
from ..agents.router_agent import RouterAgent
from ..api.repositories.chat_history_repository import ChatHistoryRepository
from ..api.repositories.trace_repository import TraceRepository
from ..hypothesis.competing_engine import CompetingHypothesisEngine
from ..inference.llm_engine import LLMEngine
from ..provenance._registry import build_default_attributors
from ..provenance.counterfactual_retriever import CounterfactualRetriever
from ..provenance.explainability import SymptomImportanceExplainer
from ..provenance.factoid_verifier import FactoidVerifier
from ..provenance.integrated_evidence import IntegratedEvidenceAttributor
from ..provenance.nnls_decomposer import NnlsDecomposer
from ..provenance.orchestrator import ExplainabilityOrchestrator
from ..provenance.paraphrase_stability import ParaphraseStabilityAnalyzer
from ..provenance.perturbation_attribution import PerturbationAttributor
from ..provenance.shapley_attributor import ShapleyAttributor
from ..provenance.source_linker import SourceLinker
from ..provenance.token_occlusion import TokenOcclusionAttributor
from ..retrieval.embedding_engine import EmbeddingEngine
from ..retrieval.episodic_retriever import EpisodicRetriever
from ..retrieval.knowledge_retriever import KnowledgeRetriever
from ..session.patient_session import PatientSessionManager


class Container:
    """Composition-root DI container.

    Implements the Dependency Injection pattern. Holds 22 lazily
    memoized component properties, each instantiated on first access
    and cached for the Container instance's lifetime via
    ``functools.cached_property``.

    Thread-safety: not thread-safe. First access to a property racing
    with another first access may instantiate the component twice under
    rare scheduling conditions. In practice the first request
    serializes this; subsequent requests see the cache. For strict
    thread-safety, pre-warm components before serving traffic.

    Attributes:
        _overrides: Mapping from property name to substitute instance.
            Checked on every property access before ``cached_property``
            fires. Copied from the constructor argument to prevent
            mutation after construction.
    """

    def __init__(self, overrides: dict[str, Any] | None = None) -> None:
        """Initialize the container.

        Args:
            overrides: Optional mapping from property name to a substitute
                instance. Checked at each property access before
                ``cached_property`` fires. The dict is copied so later
                mutations of the argument do not affect this Container.
        """
        self._overrides: dict[str, Any] = dict(overrides) if overrides else {}

    # ─── Retrieval & inference singletons ────────────────────────────

    @cached_property
    def embedding_engine(self) -> EmbeddingEngine:
        """Shared BioClinical/PubMedBERT embedding engine.

        Returns:
            The ``EmbeddingEngine`` instance, either from
            ``overrides["embedding_engine"]`` or freshly constructed.
        """
        if "embedding_engine" in self._overrides:
            return self._overrides["embedding_engine"]
        return EmbeddingEngine()

    @cached_property
    def llm_engine(self) -> LLMEngine:
        """Shared Mistral-7B / GGUF inference engine.

        Returns:
            The ``LLMEngine`` instance.
        """
        if "llm_engine" in self._overrides:
            return self._overrides["llm_engine"]
        return LLMEngine()

    @cached_property
    def knowledge_retriever(self) -> KnowledgeRetriever:
        """Shared TurboQuant knowledge-base retriever.

        Returns:
            The ``KnowledgeRetriever`` wired to
            ``self.embedding_engine``.
        """
        if "knowledge_retriever" in self._overrides:
            return self._overrides["knowledge_retriever"]
        return KnowledgeRetriever(embedding_engine=self.embedding_engine)

    @cached_property
    def episodic_retriever(self) -> EpisodicRetriever:
        """Shared episodic-memory retriever.

        Returns:
            The ``EpisodicRetriever`` wired to
            ``self.embedding_engine``.
        """
        if "episodic_retriever" in self._overrides:
            return self._overrides["episodic_retriever"]
        return EpisodicRetriever(embedding_engine=self.embedding_engine)

    # ─── Hypothesis & session singletons ─────────────────────────────

    @cached_property
    def hypothesis_engine(self) -> CompetingHypothesisEngine:
        """Shared competing-hypothesis engine (H1 suspected / H2 mimic).

        Returns:
            The ``CompetingHypothesisEngine`` wired to
            ``self.embedding_engine``.
        """
        if "hypothesis_engine" in self._overrides:
            return self._overrides["hypothesis_engine"]
        return CompetingHypothesisEngine(embedding_engine=self.embedding_engine)

    @cached_property
    def session_manager(self) -> PatientSessionManager:
        """Shared patient-session manager (SQLite-backed).

        Returns:
            The ``PatientSessionManager`` instance.
        """
        if "session_manager" in self._overrides:
            return self._overrides["session_manager"]
        return PatientSessionManager()

    # ─── 11 attributors + factoid verifier ───────────────────────────

    @cached_property
    def source_linker(self) -> SourceLinker:
        """Source-attribution linker over retrieved chunks.

        Returns:
            The ``SourceLinker`` wired to ``self.embedding_engine``.
        """
        if "source_linker" in self._overrides:
            return self._overrides["source_linker"]
        return SourceLinker(embedding_engine=self.embedding_engine)

    @cached_property
    def perturbation_attributor(self) -> PerturbationAttributor:
        """Perturbation-based passage attributor (ghost detection).

        Returns:
            The ``PerturbationAttributor`` wired to
            ``self.embedding_engine``.
        """
        if "perturbation_attributor" in self._overrides:
            return self._overrides["perturbation_attributor"]
        return PerturbationAttributor(embedding_engine=self.embedding_engine)

    @cached_property
    def factoid_verifier(self) -> FactoidVerifier:
        """Factoid-level grounding verifier.

        Returns:
            The ``FactoidVerifier`` wired to ``self.llm_engine`` and
            ``self.embedding_engine``.
        """
        if "factoid_verifier" in self._overrides:
            return self._overrides["factoid_verifier"]
        return FactoidVerifier(
            llm_engine=self.llm_engine,
            embedding_engine=self.embedding_engine,
        )

    @cached_property
    def shapley_attributor(self) -> ShapleyAttributor:
        """Monte-Carlo Shapley attributor over retrieved chunks.

        Returns:
            The ``ShapleyAttributor`` wired to
            ``self.embedding_engine``.
        """
        if "shapley_attributor" in self._overrides:
            return self._overrides["shapley_attributor"]
        return ShapleyAttributor(embedding_engine=self.embedding_engine)

    @cached_property
    def integrated_evidence_attributor(self) -> IntegratedEvidenceAttributor:
        """Aumann–Shapley path attributor over retrieved chunks.

        Returns:
            The ``IntegratedEvidenceAttributor`` wired to
            ``self.embedding_engine``.
        """
        if "integrated_evidence_attributor" in self._overrides:
            return self._overrides["integrated_evidence_attributor"]
        return IntegratedEvidenceAttributor(
            embedding_engine=self.embedding_engine
        )

    @cached_property
    def nnls_decomposer(self) -> NnlsDecomposer:
        """Non-negative least-squares chunk decomposer.

        Returns:
            The ``NnlsDecomposer`` wired to ``self.embedding_engine``.
        """
        if "nnls_decomposer" in self._overrides:
            return self._overrides["nnls_decomposer"]
        return NnlsDecomposer(embedding_engine=self.embedding_engine)

    @cached_property
    def token_occlusion_attributor(self) -> TokenOcclusionAttributor:
        """Per-answer-token occlusion attributor.

        Returns:
            The ``TokenOcclusionAttributor`` wired to
            ``self.embedding_engine`` and ``self.llm_engine``.
        """
        if "token_occlusion_attributor" in self._overrides:
            return self._overrides["token_occlusion_attributor"]
        return TokenOcclusionAttributor(
            embedding_engine=self.embedding_engine,
            llm_engine=self.llm_engine,
        )

    @cached_property
    def paraphrase_stability_analyzer(self) -> ParaphraseStabilityAnalyzer:
        """Paraphrase-based retrieval stability analyzer.

        Returns:
            The ``ParaphraseStabilityAnalyzer`` wired to
            ``self.llm_engine`` and ``self.knowledge_retriever``.
        """
        if "paraphrase_stability_analyzer" in self._overrides:
            return self._overrides["paraphrase_stability_analyzer"]
        return ParaphraseStabilityAnalyzer(
            llm_engine=self.llm_engine,
            knowledge_retriever=self.knowledge_retriever,
        )

    @cached_property
    def symptom_importance_explainer(self) -> SymptomImportanceExplainer:
        """Shared symptom-importance explainer (services 3 registry roles).

        The Strategy registry wraps this single explainer in three
        adapter dataclasses (``SymptomImportanceAdapter``,
        ``ContrastiveAlignmentAdapter``, ``EvidenceConsensusAdapter``)
        so one component services three distinct attributor names.

        Returns:
            The ``SymptomImportanceExplainer`` wired to
            ``self.embedding_engine``.
        """
        if "symptom_importance_explainer" in self._overrides:
            return self._overrides["symptom_importance_explainer"]
        return SymptomImportanceExplainer(self.embedding_engine)

    @cached_property
    def counterfactual_retriever(self) -> CounterfactualRetriever:
        """Counterfactual-retrieval attributor (memorization detection).

        Returns:
            The ``CounterfactualRetriever`` wired to
            ``self.hypothesis_engine``, ``self.embedding_engine``, and
            ``self.knowledge_retriever`` so its Strategy ``run``
            adapter has the retriever it needs to split chunks.
        """
        if "counterfactual_retriever" in self._overrides:
            return self._overrides["counterfactual_retriever"]
        return CounterfactualRetriever(
            hypothesis_engine=self.hypothesis_engine,
            embedding_engine=self.embedding_engine,
            knowledge_retriever=self.knowledge_retriever,
        )

    # ─── Agents ──────────────────────────────────────────────────────

    @cached_property
    def router_agent(self) -> RouterAgent:
        """Router agent (decides RAG vs direct vs clarification).

        Returns:
            The ``RouterAgent`` wired to ``self.llm_engine``.
        """
        if "router_agent" in self._overrides:
            return self._overrides["router_agent"]
        return RouterAgent(engine=self.llm_engine)

    @cached_property
    def main_agent(self) -> MainAgent:
        """Main diagnostic agent (answer generation).

        Returns:
            The ``MainAgent`` wired to ``self.llm_engine``.
        """
        if "main_agent" in self._overrides:
            return self._overrides["main_agent"]
        return MainAgent(engine=self.llm_engine)

    @cached_property
    def memory_agent(self) -> MemoryAgent:
        """Memory agent (profile extraction from conversation turns).

        Returns:
            The ``MemoryAgent`` wired to ``self.llm_engine``.
        """
        if "memory_agent" in self._overrides:
            return self._overrides["memory_agent"]
        return MemoryAgent(engine=self.llm_engine)

    # ─── Facade ──────────────────────────────────────────────────────

    @cached_property
    def explainability_orchestrator(self) -> ExplainabilityOrchestrator:
        """Facade over the 11-attributor explainability subsystem.

        The ``_record`` callback is a no-op placeholder; the
        ``DiagnoseService`` rebinds it to its per-request trace-event
        callback before calling ``run_all`` so timeline events land on
        the correct ``TraceRecord``.

        Returns:
            The ``ExplainabilityOrchestrator`` constructed with the 11
            attributors from ``build_default_attributors(self)``.
        """
        if "explainability_orchestrator" in self._overrides:
            return self._overrides["explainability_orchestrator"]
        return ExplainabilityOrchestrator(
            attributors=build_default_attributors(self),
            record=lambda stage, message: None,
            logger=logging.getLogger("diagnostic_rag.explainability"),
        )

    # ─── Repositories ────────────────────────────────────────────────

    @cached_property
    def trace_repository(self) -> TraceRepository:
        """In-process trace-event repository.

        Returns:
            The ``TraceRepository`` instance.
        """
        if "trace_repository" in self._overrides:
            return self._overrides["trace_repository"]
        return TraceRepository()

    @cached_property
    def chat_history_repository(self) -> ChatHistoryRepository:
        """SQLite-backed per-session chat-history repository.

        Returns:
            The ``ChatHistoryRepository`` instance wired to the shared
            ``PatientSessionManager``.
        """
        if "chat_history_repository" in self._overrides:
            return self._overrides["chat_history_repository"]
        return ChatHistoryRepository(self.session_manager)
