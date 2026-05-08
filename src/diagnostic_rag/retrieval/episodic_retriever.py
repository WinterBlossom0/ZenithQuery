"""
Episodic Case Memory Retriever — Self-improving diagnostic retrieval.

The second retrieval layer. Stores completed patient journeys
(presentation → differential → final diagnosis) as dense vectors in a
TurboQuant index (turbovec). These act as self-supervised training signals:
each solved case seeds future diagnostic priors.

When a new patient presents, the episodic retriever finds similar past
cases to inform the competing hypothesis engine with real diagnostic
outcomes — not just guidelines, but learned patterns from experience.

This is how the system learns from every solved case without fine-tuning.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
from turbovec import TurboQuantIndex

from ..core.settings import settings
from ..session.patient_session import ResolvedCase
from .embedding_engine import EmbeddingEngine

logger = logging.getLogger(__name__)


class EpisodicRetriever:
    """
    Episodic case memory retrieval layer.

    Maintains a separate TurboQuant index of completed patient journeys. Each
    entry encodes the full diagnostic path: presentation → symptoms →
    differential → final diagnosis → evidence trail.

    This layer provides experiential priors to the hypothesis engine,
    enabling pattern recognition from past cases.

    Attributes:
        embedding_engine: Shared BioClinical ModernBERT encoder.
        index_dir: Directory for persisting the TurboQuant index.
        cases: List of stored resolved cases.
        embeddings: Dense embeddings of case narratives.
        index: TurboQuantIndex (turbovec) - 16x compression vs float32.
    """

    def __init__(
        self,
        embedding_engine: EmbeddingEngine,
        index_dir: Path | None = None,
    ) -> None:
        """
        Initialize the episodic retriever.

        Loads any persisted index or creates an empty one.

        Args:
            embedding_engine: Shared embedding engine instance.
            index_dir: Directory for index persistence. Defaults to settings.
        """
        self.embedding_engine = embedding_engine
        self.index_dir = index_dir or settings.episodic_index_dir
        self.index_dir.mkdir(parents=True, exist_ok=True)

        self.cases: list[dict[str, Any]] = []
        self.embeddings: np.ndarray | None = None
        self.index: TurboQuantIndex | None = None

        # Load persisted index if available
        self._load_persisted()

    def _case_to_narrative(self, case: ResolvedCase | dict[str, Any]) -> str:
        """
        Convert a resolved case to a searchable narrative string.

        The narrative captures the complete diagnostic journey in a format
        optimized for BioClinical ModernBERT embedding.

        Args:
            case: Resolved case object or dict.

        Returns:
            Narrative text string.
        """
        if isinstance(case, ResolvedCase):
            return (
                f"Patient presentation: {case.presentation}\n"
                f"Symptoms: {', '.join(case.symptoms)}\n"
                f"Differential diagnoses: {', '.join(case.differential)}\n"
                f"Final diagnosis: {case.final_diagnosis}"
            )
        return (
            f"Patient presentation: {case.get('presentation', '')}\n"
            f"Symptoms: {', '.join(case.get('symptoms', []))}\n"
            f"Differential diagnoses: {', '.join(case.get('differential', []))}\n"
            f"Final diagnosis: {case.get('final_diagnosis', '')}"
        )

    def add_cases(self, cases: list[ResolvedCase]) -> int:
        """
        Add resolved cases to the episodic memory.

        Embeds case narratives and updates the TurboQuant index.

        Args:
            cases: List of resolved cases to add.

        Returns:
            Number of cases successfully added.
        """
        if not cases:
            return 0

        narratives = [self._case_to_narrative(c) for c in cases]
        new_embeddings = self.embedding_engine.encode_documents(narratives)

        case_dicts = []
        for case in cases:
            if isinstance(case, ResolvedCase):
                case_dicts.append({
                    "case_id": case.case_id,
                    "session_id": case.session_id,
                    "presentation": case.presentation,
                    "symptoms": case.symptoms,
                    "differential": case.differential,
                    "final_diagnosis": case.final_diagnosis,
                    "evidence_trail": case.evidence_trail,
                    "resolved_at": case.resolved_at,
                })
            else:
                case_dicts.append(case)

        # Update in-memory state
        self.cases.extend(case_dicts)

        if self.embeddings is None:
            self.embeddings = new_embeddings
        else:
            self.embeddings = np.vstack([self.embeddings, new_embeddings])

        # Rebuild TurboQuant index (16x compression)
        dim = self.embeddings.shape[1]
        self.index = TurboQuantIndex(dim=dim, bit_width=4)
        self.index.add(self.embeddings)

        # Persist
        self._save_persisted()

        logger.info("Added %d cases to episodic memory (total: %d)", len(cases), len(self.cases))
        return len(cases)

    def search(
        self,
        query: str,
        top_k: int | None = None,
    ) -> list[dict[str, Any]]:
        """
        Search episodic memory for similar past cases.

        Args:
            query: Patient presentation or symptom description.
            top_k: Number of similar cases to return.

        Returns:
            List of similar past cases with similarity scores.
            Empty list if no episodic memory exists yet.
        """
        if self.index is None:
            return []

        k = max(1, min(top_k or settings.episodic_top_k, len(self.cases)))
        query_embedding = self.embedding_engine.encode_query(query)
        scores, indices = self.index.search(query_embedding, k=k)

        results = []
        for idx, score in zip(indices[0].tolist(), scores[0].tolist()):
            if idx < 0 or idx >= len(self.cases):
                continue
            case = self.cases[idx].copy()
            case["similarity_score"] = round(float(score), 6)
            results.append(case)

        return results

    def search_by_symptoms(
        self,
        symptoms: list[str],
        top_k: int | None = None,
    ) -> list[dict[str, Any]]:
        """
        Search episodic memory using a symptom list.

        Constructs a query from symptom terms for embedding-based search.

        Args:
            symptoms: List of symptom strings.
            top_k: Number of results.

        Returns:
            Similar past cases.
        """
        if not symptoms:
            return []
        query = "Patient presenting with: " + ", ".join(symptoms)
        return self.search(query, top_k=top_k)

    def _save_persisted(self) -> None:
        """Persist index and case metadata to disk."""
        if self.index is None:
            return

        index_path = self.index_dir / "episodic.tq"
        cases_path = self.index_dir / "episodic_cases.json"
        emb_path = self.index_dir / "episodic_embeddings.npy"

        self.index.write(str(index_path))
        np.save(str(emb_path), self.embeddings)
        with cases_path.open("w", encoding="utf-8") as f:
            json.dump(self.cases, f, ensure_ascii=False, indent=2)

        logger.info("Episodic memory persisted: %d cases (TurboQuant)", len(self.cases))

    def _load_persisted(self) -> None:
        """Load persisted index and case metadata from disk."""
        index_path = self.index_dir / "episodic.tq"
        cases_path = self.index_dir / "episodic_cases.json"
        emb_path = self.index_dir / "episodic_embeddings.npy"

        if index_path.exists() and cases_path.exists() and emb_path.exists():
            with cases_path.open("r", encoding="utf-8") as f:
                self.cases = json.load(f)
            
            self.embeddings = np.load(str(emb_path))
            dim = self.embeddings.shape[1]
            self.index = TurboQuantIndex(dim=dim, bit_width=4)
            self.index.add(self.embeddings)

            logger.info("Loaded episodic memory: %d cases (TurboQuant)", len(self.cases))

    def stats(self) -> dict[str, Any]:
        """Return episodic memory statistics.

        Returns:
            Dict with total_cases, index_size, index_dir, embedding_dim,
            index_type, and compression ratio.
        """
        return {
            "total_cases": len(self.cases),
            "index_size": len(self.cases),
            "index_dir": str(self.index_dir),
            "embedding_dim": self.embeddings.shape[1] if self.embeddings is not None else 0,
            "index_type": "TurboQuant (turbovec)",
            "compression": "16x (4-bit)",
        }
