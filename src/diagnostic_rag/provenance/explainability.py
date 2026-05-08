"""Symptom-ablation explainability and Strategy adapters for the orchestrator.

Provides the ``SymptomImportanceExplainer`` class (zero-shot symptom ablation,
contrastive alignment, and evidence consensus) plus three thin Strategy
adapters that expose each method as an ``ExplainabilityAttributor``-conforming
``run()`` entry point.

Invariants:
    * ``explain`` returns weights summing to exactly 100.0 (via largest-remainder).
    * ``contrastive_explain`` returns one entry per symptom, sorted by strength.
    * ``analyze_consensus`` returns a score in [0, 1] and a human-readable status.

Dependencies:
    * diagnostic_rag.retrieval.embedding_engine.EmbeddingEngine — shared encoder.
    * diagnostic_rag.provenance._protocol — Strategy protocol and dataclasses.

Example:
    >>> explainer = SymptomImportanceExplainer(engine)
    >>> weights = explainer.explain("Pneumonia", ["cough", "fever"])
    >>> assert abs(sum(weights.values()) - 100.0) < 1e-9
"""

import logging
import math
from typing import Any

import numpy as np

from ..retrieval.embedding_engine import EmbeddingEngine

logger = logging.getLogger(__name__)


def _largest_remainder(values: list[float], total: float = 100.0) -> list[float]:
    """Distribute *total* among *values* proportionally using the Hare quota method.

    Args:
        values: Non-negative weights to distribute proportionally.
        total: Target sum for the output list.

    Returns:
        A list of floats that sum to exactly *total*.
    """
    s = sum(values)
    if s == 0:
        # All values are zero — distribute evenly using the same algorithm on uniform weights.
        n = len(values)
        scaled = [total / n for _ in values]
    else:
        scaled = [v * total / s for v in values]

    floors = [math.floor(sv) for sv in scaled]
    remainders = [sv - f for sv, f in zip(scaled, floors)]

    # Number of remaining units to distribute
    remainder_units = int(total) - sum(floors)

    # Indices sorted by descending remainder (ties broken by position for stability)
    indices = sorted(range(len(remainders)), key=lambda i: -remainders[i])

    for i in indices[:remainder_units]:
        floors[i] += 1

    return [float(f) for f in floors]


class SymptomImportanceExplainer:
    """Zero-shot symptom-ablation explainer for diagnostic decisions.

    Explains a diagnostic decision by calculating the semantic impact of each
    symptom on the final diagnosis. Embeds the full symptom list, then
    iteratively ablates (removes) one symptom at a time to measure how much
    the semantic similarity to the diagnosis drops.

    Implements the Strategy pattern via the ExplainabilityAttributor Protocol
    (indirectly, through the three adapter dataclasses below).
    """

    def __init__(self, embedding_engine: EmbeddingEngine) -> None:
        """Initialize with the shared embedding engine.

        Args:
            embedding_engine: The shared EmbeddingEngine instance.
        """
        self.embedding_engine = embedding_engine

    def explain(self, diagnosis: str, symptoms: list[str]) -> dict[str, float]:
        """Compute per-symptom importance weights for a given diagnosis.

        Args:
            diagnosis: The clinical diagnosis to attribute to.
            symptoms: The symptoms observed. An empty list is a legitimate
                input (no symptoms extracted yet) and returns an empty dict;
                this is the mathematically correct result, not a silent fallback.

        Returns:
            A dict mapping each symptom to its importance percentage (summing
            to 100.0 when non-empty). Empty when symptoms is empty or the
            diagnosis is 'undetermined'.
        """
        # Empty symptoms is a legitimate state (first turn, pre-extraction).
        # Return {} because there is nothing to weight — NOT a fallback for
        # a failed computation.
        if not symptoms:
            return {}

        if not diagnosis or diagnosis.lower() == "undetermined":
            return {}
            
        full_text = ", ".join(symptoms)
        diag_emb = self.embedding_engine.encode_query(diagnosis).flatten()
        full_emb = self.embedding_engine.encode_query(full_text).flatten()
        
        # Base similarity with all symptoms present
        base_sim = float(np.dot(diag_emb, full_emb))
        
        importance = {}
        for sym in symptoms:
            # Ablate this symptom
            ablated_list = [s for s in symptoms if s != sym]
            ablated_text = ", ".join(ablated_list) if ablated_list else "no symptoms"
            
            ablated_emb = self.embedding_engine.encode_query(ablated_text).flatten()
            ablated_sim = float(np.dot(diag_emb, ablated_emb))
            
            # The impact is how much the similarity drops when the symptom is removed
            drop = base_sim - ablated_sim
            importance[sym] = max(0.0, drop)
            
        # Normalize to percentages
        total_impact = sum(importance.values())
        n = len(symptoms)
        if total_impact > 0:
            raw_pcts = [(importance[s] / total_impact) * 100.0 for s in symptoms]
            rounded = _largest_remainder(raw_pcts, 100.0)
            importance = {s: rounded[i] for i, s in enumerate(symptoms)}
        else:
            # If no drops (e.g., all negative), distribute evenly
            even = _largest_remainder([1.0] * n, 100.0)
            importance = {s: even[i] for i, s in enumerate(symptoms)}
            
        # Return sorted descending by importance
        return dict(sorted(importance.items(), key=lambda item: item[1], reverse=True))

    def contrastive_explain(self, h1: str, h2: str, symptoms: list[str]) -> list[dict]:
        """Determine whether each symptom leans toward H1 or H2.

        Zero-shot contrastive explainer: for each symptom, computes cosine
        similarity to both hypotheses and categorizes the lean direction.

        Args:
            h1: Suspected diagnosis (hypothesis 1).
            h2: Dangerous mimic diagnosis (hypothesis 2).
            symptoms: List of patient symptoms to evaluate.

        Returns:
            A list of dicts with keys ``symptom``, ``lean``
            (``"H1"``/``"H2"``/``"Shared"``), and ``strength``
            (float in [-1.0, 1.0]), sorted by descending strength.
        """
        if not symptoms or not h1 or not h2:
            return []
            
        h1_emb = self.embedding_engine.encode_query(h1).flatten()
        h2_emb = self.embedding_engine.encode_query(h2).flatten()
        
        results = []
        for sym in symptoms:
            sym_emb = self.embedding_engine.encode_query(sym).flatten()
            
            sim_h1 = float(np.dot(sym_emb, h1_emb))
            sim_h2 = float(np.dot(sym_emb, h2_emb))
            
            # Difference: positive means leans H1, negative means leans H2
            diff = sim_h1 - sim_h2
            
            # Categorize the lean
            if diff > 0.05:
                lean = "H1"
                strength = min(1.0, diff * 3.0) # Scale up for UI
            elif diff < -0.05:
                lean = "H2"
                strength = max(-1.0, diff * 3.0)
            else:
                lean = "Shared"
                strength = 0.0
                
            results.append({
                "symptom": sym,
                "lean": lean,
                "strength": round(strength, 3)
            })
            
        # Sort by strength (H1 leaners first, then shared, then H2 leaners)
        return sorted(results, key=lambda x: x["strength"], reverse=True)
        
    def analyze_consensus(self, retrieved_chunks: list[Any]) -> dict[str, Any]:
        """Compute pairwise semantic agreement among top retrieved chunks.

        If all chunks say the same thing, consensus is high. If they
        conflict, consensus is low.

        Args:
            retrieved_chunks: Retrieved knowledge-base chunks (dicts or
                objects with a ``text`` attribute). At least 2 are needed
                for a meaningful score.

        Returns:
            A dict with keys ``score`` (float in [0, 1]) and ``status``
            (one of ``"Strong Agreement"``, ``"Moderate Agreement"``,
            ``"Conflicting / High Variance"``, or
            ``"Not enough evidence"``).
        """
        if not retrieved_chunks or len(retrieved_chunks) < 2:
            return {"score": 1.0, "status": "Not enough evidence"}
            
        # Just take the text of top 5 chunks to keep it fast
        texts = []
        for chunk in retrieved_chunks[:5]:
            if isinstance(chunk, dict):
                texts.append(chunk.get("text", ""))
            else:
                texts.append(getattr(chunk, "text", ""))
        
        # Filter out empty texts
        texts = [t for t in texts if t]
        if len(texts) < 2:
            return {"score": 1.0, "status": "Not enough evidence"}
            
        embs = [self.embedding_engine.encode_query(t).flatten() for t in texts]
        
        pairwise_sims = []
        for i in range(len(embs)):
            for j in range(i + 1, len(embs)):
                sim = float(np.dot(embs[i], embs[j]))
                pairwise_sims.append(sim)
                
        if not pairwise_sims:
            return {"score": 1.0, "status": "Not enough evidence"}
            
        avg_consensus = sum(pairwise_sims) / len(pairwise_sims)
        
        if avg_consensus > 0.85:
            status = "Strong Agreement"
        elif avg_consensus > 0.70:
            status = "Moderate Agreement"
        else:
            status = "Conflicting / High Variance"
            
        return {
            "score": round(avg_consensus, 3),
            "status": status
        }


# ─── Strategy Adapters for the ExplainabilityAttributor Protocol ──────────────

from dataclasses import dataclass

from ._protocol import AttributorContext, AttributorReport


@dataclass
class SymptomImportanceAdapter:
    """Strategy adapter: exposes SymptomImportanceExplainer.explain as run().

    Implements the Strategy pattern via the ExplainabilityAttributor Protocol.
    One of three thin wrappers around the shared
    ``SymptomImportanceExplainer`` instance, each servicing a distinct
    registry role.

    Attributes:
        explainer: The shared ``SymptomImportanceExplainer`` instance
            sourced from the Container.
    """

    explainer: "SymptomImportanceExplainer"

    def run(self, context: AttributorContext) -> AttributorReport:
        """Adapt ``explainer.explain`` to the Strategy protocol.

        Args:
            context: The shared ``AttributorContext`` carrying the patient
                profile and hypothesis result.

        Returns:
            An ``AttributorReport`` with ``name="symptom_importance"`` and
            a payload of ``{"weights": {...}}``.

        Raises:
            Exception: Propagated unchanged from
                ``SymptomImportanceExplainer.explain``.
        """
        weights = self.explainer.explain(
            context.hypothesis_result.suspected.diagnosis,
            context.profile.symptoms,
        )
        return AttributorReport(
            name="symptom_importance",
            payload={"weights": weights},
            latency_ms=0.0,
            seed=None,
        )


@dataclass
class ContrastiveAlignmentAdapter:
    """Strategy adapter: exposes SymptomImportanceExplainer.contrastive_explain as run().

    Implements the Strategy pattern via the ExplainabilityAttributor Protocol.
    One of three thin wrappers around the shared
    ``SymptomImportanceExplainer`` instance, each servicing a distinct
    registry role.

    Attributes:
        explainer: The shared ``SymptomImportanceExplainer`` instance
            sourced from the Container.
    """

    explainer: "SymptomImportanceExplainer"

    def run(self, context: AttributorContext) -> AttributorReport:
        """Adapt ``explainer.contrastive_explain`` to the Strategy protocol.

        Args:
            context: The shared ``AttributorContext`` carrying the patient
                profile and hypothesis result.

        Returns:
            An ``AttributorReport`` with ``name="contrastive_alignment"``
            and a payload of ``{"items": [...]}``.

        Raises:
            Exception: Propagated unchanged from
                ``SymptomImportanceExplainer.contrastive_explain``.
        """
        items = self.explainer.contrastive_explain(
            context.hypothesis_result.suspected.diagnosis,
            context.hypothesis_result.dangerous_mimic.diagnosis,
            context.profile.symptoms,
        )
        return AttributorReport(
            name="contrastive_alignment",
            payload={"items": items},
            latency_ms=0.0,
            seed=None,
        )


@dataclass
class EvidenceConsensusAdapter:
    """Strategy adapter: exposes SymptomImportanceExplainer.analyze_consensus as run().

    Implements the Strategy pattern via the ExplainabilityAttributor Protocol.
    One of three thin wrappers around the shared
    ``SymptomImportanceExplainer`` instance, each servicing a distinct
    registry role.

    Attributes:
        explainer: The shared ``SymptomImportanceExplainer`` instance
            sourced from the Container.
    """

    explainer: "SymptomImportanceExplainer"

    def run(self, context: AttributorContext) -> AttributorReport:
        """Adapt ``explainer.analyze_consensus`` to the Strategy protocol.

        Args:
            context: The shared ``AttributorContext`` carrying the
                retrieved chunks.

        Returns:
            An ``AttributorReport`` with ``name="evidence_consensus"`` and
            a payload of ``{"score": float, "status": str}``.

        Raises:
            Exception: Propagated unchanged from
                ``SymptomImportanceExplainer.analyze_consensus``.
        """
        consensus = self.explainer.analyze_consensus(context.chunks)
        return AttributorReport(
            name="evidence_consensus",
            payload=consensus,
            latency_ms=0.0,
            seed=None,
        )
