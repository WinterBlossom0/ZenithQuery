"""
Main Agent - Full Diagnostic with RAG Context

Has full context including:
- Patient profile from session
- Retrieved knowledge base chunks  
- Retrieved episodic cases
- Hypothesis results

This is the agent that performs the heavy diagnostic lifting.
"""

from __future__ import annotations

import logging
from typing import Any

from ..core.settings import settings
from ..inference.llm_engine import LLMEngine

logger = logging.getLogger(__name__)


class MainAgent:
    """Main Diagnostic Agent with full RAG context.

    Receives patient profile, retrieved knowledge chunks, episodic cases,
    and competing hypothesis results, then delegates generation to the
    shared LLMEngine for diagnostic reasoning.

    Attributes:
        engine: Shared LLMEngine instance for text generation.
    """

    def __init__(self, engine: LLMEngine) -> None:
        """Initialize the main diagnostic agent.

        Args:
            engine: Shared LLMEngine instance.
        """
        self.engine = engine

    def diagnose(
        self,
        query: str,
        patient_context: dict[str, Any] | None = None,
        hypothesis_h1: dict[str, Any] | None = None,
        hypothesis_h2: dict[str, Any] | None = None,
        discriminative_evidence: list[dict[str, Any]] | None = None,
        episodic_cases: list[dict[str, Any]] | None = None,
        chat_history: list[dict[str, str]] | None = None,
        prior_hypotheses: list[dict[str, Any]] | None = None,
        max_tokens: int = settings.max_tokens,
    ) -> dict[str, Any]:
        """Generate a diagnostic assessment using the full RAG pipeline.

        Args:
            query: Patient presentation or clinical question.
            patient_context: Structured patient demographics and history.
            hypothesis_h1: Primary suspected diagnosis from hypothesis engine.
            hypothesis_h2: Dangerous mimic hypothesis from hypothesis engine.
            discriminative_evidence: Evidence scored for discriminative value.
            episodic_cases: Similar past cases from episodic memory.
            chat_history: Recent conversation turns (last 10 for Mem0-style
                continuity across the session).
            prior_hypotheses: Past hypothesis snapshots (last 10) so the
                model knows the working theory from earlier turns.
            max_tokens: Maximum tokens to generate.

        Returns:
            Dict containing the generated answer, token counts, latency,
            and TurboQuant compression statistics.
        """
        return self.engine.generate(
            query=query,
            patient_context=patient_context,
            hypothesis_h1=hypothesis_h1,
            hypothesis_h2=hypothesis_h2,
            discriminative_evidence=discriminative_evidence,
            episodic_cases=episodic_cases,
            chat_history=chat_history,
            prior_hypotheses=prior_hypotheses,
            max_tokens=max_tokens,
        )
    

