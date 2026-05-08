"""Canonical ordered registry of the 11 attributors.

Single source of truth for attributor ordering used by the orchestrator,
the response schema, and the contract test. Importing from
``diagnostic_rag.api`` is forbidden here so the provenance layer has no
upstream dependency on the adapter layer (Req 4.4).

Invariants:
    * ``ATTRIBUTOR_NAMES`` has exactly 11 names in the documented order.
    * ``build_default_attributors(container)`` returns a list of the same
      length as ``ATTRIBUTOR_NAMES`` aligned position-for-position.

Dependencies:
    * diagnostic_rag.provenance._protocol.ExplainabilityAttributor — the
      return type of every list element.
    * diagnostic_rag.provenance.explainability — the three
      ``SymptomImportanceExplainer`` adapter wrappers for slots 6-8.
    * diagnostic_rag.core.container.Container — forward-referenced under
      ``TYPE_CHECKING`` only, never imported at runtime.

Example:
    >>> names = ATTRIBUTOR_NAMES
    >>> attributors = build_default_attributors(container)
    >>> assert len(attributors) == len(names)
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from ._protocol import ExplainabilityAttributor
from .explainability import (
    ContrastiveAlignmentAdapter,
    EvidenceConsensusAdapter,
    SymptomImportanceAdapter,
)

if TYPE_CHECKING:
    from ..core.container import Container


ATTRIBUTOR_NAMES: tuple[str, ...] = (
    "shapley",
    "integrated_evidence",
    "nnls_decomposition",
    "token_occlusion",
    "paraphrase_stability",
    "symptom_importance",
    "contrastive_alignment",
    "evidence_consensus",
    "perturbation",
    "source_attribution",
    "counterfactual_retrieval",
)


def build_default_attributors(
    container: "Container",
) -> list[ExplainabilityAttributor]:
    """Return attributor instances aligned one-to-one with ATTRIBUTOR_NAMES.

    Slots 6-8 wrap the shared ``container.symptom_importance_explainer``
    in three thin Strategy adapters because that single explainer
    services three registry roles (``symptom_importance``,
    ``contrastive_alignment``, ``evidence_consensus``) via three
    different native methods.

    Args:
        container: Composition root. Each concrete attributor is sourced
            from its dedicated Container property.

    Returns:
        A list of 11 ``ExplainabilityAttributor``-conforming objects in
        registry order.

    Raises:
        AssertionError: If the constructed list length differs from
            ``len(ATTRIBUTOR_NAMES)``. The assertion guards against
            silent drift between the registry tuple and the builder
            function.
    """
    symptom_explainer = container.symptom_importance_explainer
    attributors: list[ExplainabilityAttributor] = [
        container.shapley_attributor,
        container.integrated_evidence_attributor,
        container.nnls_decomposer,
        container.token_occlusion_attributor,
        container.paraphrase_stability_analyzer,
        SymptomImportanceAdapter(symptom_explainer),
        ContrastiveAlignmentAdapter(symptom_explainer),
        EvidenceConsensusAdapter(symptom_explainer),
        container.perturbation_attributor,
        container.source_linker,
        container.counterfactual_retriever,
    ]
    assert len(attributors) == len(ATTRIBUTOR_NAMES), (
        f"build_default_attributors returned {len(attributors)} "
        f"but ATTRIBUTOR_NAMES has {len(ATTRIBUTOR_NAMES)}"
    )
    return attributors
