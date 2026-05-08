"""
Competing Hypothesis Engine — Dual diagnostic hypothesis generation.

For every patient query, this engine:
    1. Generates H1 (suspected diagnosis) from retrieval + patient context
    2. Generates H2 (most dangerous mimic) — the diagnosis you cannot afford to miss
    3. Scores evidence discriminatively: support_for_H1 − penalty_for_H2
    4. Surfaces only documents that actively separate the two hypotheses

This adversarial design prevents anchoring bias — the tendency to over-commit
to the first plausible diagnosis while missing critical differentials.

Clinical rationale: The most dangerous mimic is not the most likely alternative;
it is the diagnosis whose miss would cause the greatest harm. E.g., when
evaluating chest pain, missing an aortic dissection (rare but lethal) matters
more than missing GERD (common but benign).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..retrieval.embedding_engine import EmbeddingEngine
from ..core.text_ops import split_sentences, tokenize_words

logger = logging.getLogger(__name__)


# ─── Dangerous Mimic Knowledge Base ──────────────────────────────────────────

# Mapping of common presentations to their most dangerous mimics.
# This is the core clinical safety knowledge that prevents missed diagnoses.
DANGEROUS_MIMICS: dict[str, list[dict[str, str]]] = {
    "chest pain": [
        {"mimic": "aortic dissection", "reason": "Rapidly fatal if missed. Presents like MI but requires opposite treatment."},
        {"mimic": "pulmonary embolism", "reason": "Can present as pleuritic chest pain. D-dimer + CT-PA needed."},
        {"mimic": "tension pneumothorax", "reason": "Rapidly progressive. Requires immediate decompression."},
        {"mimic": "cardiac tamponade", "reason": "Beck's triad. Requires emergency pericardiocentesis."},
    ],
    "headache": [
        {"mimic": "subarachnoid hemorrhage", "reason": "Thunderclap headache. 'Worst headache of my life.' CT + LP."},
        {"mimic": "meningitis", "reason": "Fever + headache + neck stiffness. Empiric antibiotics before LP."},
        {"mimic": "temporal arteritis", "reason": "Age >50 + jaw claudication. Risk of permanent vision loss."},
        {"mimic": "intracranial mass", "reason": "Progressive headache with focal deficits. Needs neuroimaging."},
    ],
    "abdominal pain": [
        {"mimic": "ruptured ectopic pregnancy", "reason": "Reproductive-age female. Beta-hCG + ultrasound."},
        {"mimic": "mesenteric ischemia", "reason": "'Pain out of proportion to exam.' High mortality if delayed."},
        {"mimic": "abdominal aortic aneurysm rupture", "reason": "Pulsatile mass + hemodynamic instability."},
        {"mimic": "perforated viscus", "reason": "Free air on upright XR. Requires emergency surgery."},
    ],
    "shortness of breath": [
        {"mimic": "pulmonary embolism", "reason": "Wells criteria. D-dimer or CT-PA."},
        {"mimic": "tension pneumothorax", "reason": "Absent breath sounds + tracheal deviation."},
        {"mimic": "anaphylaxis", "reason": "Rapid onset with urticaria/angioedema. Epinephrine IM."},
        {"mimic": "acute heart failure", "reason": "BNP + CXR. May need emergent BiPAP/intubation."},
    ],
    "fever": [
        {"mimic": "sepsis", "reason": "qSOFA score. Source identification + early antibiotics."},
        {"mimic": "meningitis", "reason": "Kernig/Brudzinski signs. Empiric treatment before culture results."},
        {"mimic": "necrotizing fasciitis", "reason": "Pain disproportionate to appearance. Surgical emergency."},
    ],
    "syncope": [
        {"mimic": "cardiac arrhythmia", "reason": "ECG + monitoring. Brugada, long QT, WPW."},
        {"mimic": "aortic stenosis", "reason": "Exertional syncope. Murmur on exam. Echo needed."},
        {"mimic": "pulmonary embolism", "reason": "Massive PE causing hemodynamic compromise."},
    ],
    "back pain": [
        {"mimic": "cauda equina syndrome", "reason": "Saddle anesthesia + urinary retention. Surgical emergency."},
        {"mimic": "epidural abscess", "reason": "Fever + back pain + neurological deficits. MRI urgent."},
        {"mimic": "aortic dissection", "reason": "Tearing back pain + blood pressure differential."},
    ],
}


# ─── Data Models ──────────────────────────────────────────────────────────────


@dataclass
class Hypothesis:
    """A diagnostic hypothesis with supporting evidence.

    Attributes:
        diagnosis: The proposed diagnosis name.
        hypothesis_type: 'suspected' for H1, 'dangerous_mimic' for H2.
        rationale: Why this hypothesis was generated.
        key_features: Clinical features that support this hypothesis.
        confidence: Confidence score (0.0 to 1.0).
    """
    diagnosis: str
    hypothesis_type: str  # 'suspected' or 'dangerous_mimic'
    rationale: str
    key_features: list[str] = field(default_factory=list)
    confidence: float = 0.0


@dataclass
class ScoredDocument:
    """A retrieved document scored for discriminative value.

    Attributes:
        chunk_id: Document chunk identifier.
        title: Document title.
        text: Document text.
        source: Source collection.
        support_h1: How strongly this document supports the suspected diagnosis.
        support_h2: How strongly this document supports the dangerous mimic.
        discriminative_score: support_h1 - penalty_h2. Positive = separates hypotheses.
        key_sentence: The most discriminative sentence in the document.
        verdict: 'supports_suspected', 'supports_mimic', or 'ambiguous'.
    """
    chunk_id: str
    title: str
    text: str
    source: str
    support_h1: float
    support_h2: float
    discriminative_score: float
    key_sentence: str = ""
    verdict: str = "ambiguous"


@dataclass
class HypothesisResult:
    """Complete output from the competing hypothesis engine.

    Attributes:
        suspected: The primary suspected diagnosis (H1).
        dangerous_mimic: The most dangerous mimic (H2).
        scored_documents: All retrieved documents with discriminative scores.
        discriminative_documents: Only documents that actively separate hypotheses.
        safety_alerts: Documents that strongly support the dangerous mimic.
        summary: Human-readable summary of the hypothesis comparison.
    """
    suspected: Hypothesis
    dangerous_mimic: Hypothesis
    scored_documents: list[ScoredDocument]
    discriminative_documents: list[ScoredDocument]
    safety_alerts: list[ScoredDocument]
    summary: str


# ─── Competing Hypothesis Engine ──────────────────────────────────────────────


class CompetingHypothesisEngine:
    """
    Generates two competing hypotheses for every diagnostic query.

    For every patient presentation:
        1. Identify the most likely diagnosis (H1: suspected)
        2. Identify the most dangerous mimic (H2: what you can't miss)
        3. Score every retrieved document for discriminative value
        4. Surface only documents that help separate H1 from H2

    This prevents anchoring bias and ensures safety-critical differentials
    are never overlooked.

    Attributes:
        embedding_engine: Shared embedding engine for similarity computation.
    """

    def __init__(self, embedding_engine: EmbeddingEngine) -> None:
        self.embedding_engine = embedding_engine

    def generate_hypotheses(
        self,
        query: str,
        symptoms: list[str],
        patient_context: dict[str, Any] | None = None,
        retrieved_chunks: list[dict[str, Any]] | None = None,
        episodic_cases: list[dict[str, Any]] | None = None,
    ) -> tuple[Hypothesis, Hypothesis]:
        """Generate two competing diagnostic hypotheses.

        Produces H1 (most likely suspected diagnosis) from retrieved evidence
        and episodic memory, and H2 (most dangerous mimic) from the clinical
        safety knowledge base.

        Args:
            query: Patient presentation text.
            symptoms: Extracted symptom list.
            patient_context: Patient demographics and history.
            retrieved_chunks: Knowledge base retrieval results.
            episodic_cases: Similar past cases from episodic memory.

        Returns:
            Tuple of (suspected_hypothesis, dangerous_mimic_hypothesis).
        """
        # [HYPOTHESIS] Generate two competing diagnoses: suspected and dangerous mimic.
        # | AFFECTS: Main Agent prompt, discriminative evidence ranking, verification logic.
        # | NOTE: H2 always sourced from DANGEROUS_MIMICS dict (clinical safety priority).
        #   Prevents anchoring bias by forcing consideration of high-harm-if-missed alternatives.
        # Identify the primary presentation category
        presentation = self._identify_presentation(query, symptoms)

        # Generate H1: Suspected diagnosis from retrieved evidence
        suspected = self._generate_suspected(
            query, symptoms, presentation, retrieved_chunks, episodic_cases
        )

        # Generate H2: Most dangerous mimic from safety knowledge base
        dangerous_mimic = self._generate_dangerous_mimic(
            presentation, symptoms, patient_context
        )

        return suspected, dangerous_mimic

    def score_evidence(
        self,
        documents: list[dict[str, Any]],
        suspected: Hypothesis,
        dangerous_mimic: Hypothesis,
    ) -> list[ScoredDocument]:
        """
        Score each document for discriminative value between H1 and H2.

        Computes: discriminative_score = support_for_H1 − penalty_for_H2

        Documents with positive discriminative scores actively help separate
        the two hypotheses. Documents supporting the mimic are flagged as
        safety-critical counter-evidence.

        Args:
            documents: Retrieved document chunks.
            suspected: H1 hypothesis.
            dangerous_mimic: H2 hypothesis.

        Returns:
            List of ScoredDocument with discriminative scores.
        """
        if not documents:
            return []

        # Embed diagnosis terms for similarity computation
        h1_embedding = self.embedding_engine.encode_query(
            f"evidence for {suspected.diagnosis}: {suspected.rationale}"
        )
        h2_embedding = self.embedding_engine.encode_query(
            f"evidence for {dangerous_mimic.diagnosis}: {dangerous_mimic.rationale}"
        )

        scored = []
        for doc in documents:
            doc_text = f"{doc.get('title', '')}\n{doc.get('text', '')}"
            doc_embedding = self.embedding_engine.encode_query(doc_text)

            # Cosine similarity to each hypothesis
            support_h1 = float(np.dot(doc_embedding.flatten(), h1_embedding.flatten()))
            support_h2 = float(np.dot(doc_embedding.flatten(), h2_embedding.flatten()))

            # Discriminative score: positive = supports H1 over H2
            discriminative = support_h1 - support_h2

            # Find the most discriminative sentence
            key_sentence = self._find_key_sentence(
                doc.get("text", ""), suspected.diagnosis, dangerous_mimic.diagnosis
            )

            # Determine verdict
            if discriminative > 0.05:
                verdict = "supports_suspected"
            elif discriminative < -0.05:
                verdict = "supports_mimic"
            else:
                verdict = "ambiguous"

            scored.append(ScoredDocument(
                chunk_id=doc.get("chunk_id", ""),
                title=doc.get("title", ""),
                text=doc.get("text", ""),
                source=doc.get("source", ""),
                support_h1=round(support_h1, 6),
                support_h2=round(support_h2, 6),
                discriminative_score=round(discriminative, 6),
                key_sentence=key_sentence,
                verdict=verdict,
            ))

        # Sort by discriminative value (most separating first)
        scored.sort(key=lambda d: abs(d.discriminative_score), reverse=True)
        return scored

    def run(
        self,
        query: str,
        symptoms: list[str],
        retrieved_chunks: list[dict[str, Any]],
        patient_context: dict[str, Any] | None = None,
        episodic_cases: list[dict[str, Any]] | None = None,
    ) -> HypothesisResult:
        """
        Run the full competing hypothesis pipeline.

        End-to-end: generate hypotheses → score evidence → filter results.

        Args:
            query: Patient presentation.
            symptoms: Extracted symptoms.
            retrieved_chunks: Knowledge base retrieval results.
            patient_context: Patient demographics and history.
            episodic_cases: Similar past cases from episodic memory.

        Returns:
            HypothesisResult with all scored and filtered documents.
        """
        # Step 1: Generate competing hypotheses
        suspected, dangerous_mimic = self.generate_hypotheses(
            query, symptoms, patient_context, retrieved_chunks, episodic_cases
        )

        # Step 2: Score all retrieved documents
        scored_documents = self.score_evidence(
            retrieved_chunks, suspected, dangerous_mimic
        )

        # Step 3: Filter to discriminative documents only
        discriminative_documents = [
            d for d in scored_documents if abs(d.discriminative_score) > 0.02
        ]

        # Step 4: Identify safety alerts (documents supporting the mimic)
        safety_alerts = [
            d for d in scored_documents if d.verdict == "supports_mimic"
        ]

        # Step 5: Build summary
        summary = self._build_summary(
            suspected, dangerous_mimic, scored_documents, safety_alerts
        )

        return HypothesisResult(
            suspected=suspected,
            dangerous_mimic=dangerous_mimic,
            scored_documents=scored_documents,
            discriminative_documents=discriminative_documents,
            safety_alerts=safety_alerts,
            summary=summary,
        )

    # ─── Internal Methods ─────────────────────────────────────────────────

    def _identify_presentation(
        self, query: str, symptoms: list[str]
    ) -> str:
        """Identify the primary presentation category from symptoms."""
        query_lower = query.lower()
        all_text = f"{query_lower} {' '.join(symptoms)}".lower()

        # Match against known presentation categories
        for category in DANGEROUS_MIMICS:
            if category in all_text:
                return category

        # Default to the first symptom if no category matches
        return symptoms[0] if symptoms else "unspecified presentation"

    def _generate_suspected(
        self,
        query: str,
        symptoms: list[str],
        presentation: str,
        retrieved_chunks: list[dict[str, Any]] | None,
        episodic_cases: list[dict[str, Any]] | None,
    ) -> Hypothesis:
        """Generate H1: the most likely diagnosis from evidence."""
        # Check episodic memory first for prior experience
        diagnosis = "undetermined"
        rationale = f"Based on presentation: {presentation}"
        confidence = 0.3
        features = list(symptoms)

        if episodic_cases:
            # Use the most similar past case's final diagnosis as a prior
            top_case = episodic_cases[0]
            diagnosis = top_case.get("final_diagnosis", diagnosis)
            rationale = (
                f"Similar past case (similarity: {top_case.get('similarity_score', 0):.3f}): "
                f"{top_case.get('presentation', '')[:100]}"
            )
            confidence = min(0.8, top_case.get("similarity_score", 0.3))

        elif retrieved_chunks:
            # Extract likely diagnosis from retrieved evidence
            diagnosis = self._extract_likely_diagnosis(retrieved_chunks, symptoms)
            rationale = f"Inferred from {len(retrieved_chunks)} retrieved evidence documents"
            
            # Dynamic confidence based on retrieval scores
            top_scores = [c.get("score", 0.5) for c in retrieved_chunks[:3]]
            avg_score = sum(top_scores) / len(top_scores) if top_scores else 0.5
            # Scale RRF scores roughly into a 0.3 - 0.85 confidence band
            confidence = min(0.85, max(0.3, avg_score * 1.5))

        return Hypothesis(
            diagnosis=diagnosis,
            hypothesis_type="suspected",
            rationale=rationale,
            key_features=features,
            confidence=confidence,
        )

    def _generate_dangerous_mimic(
        self,
        presentation: str,
        symptoms: list[str],
        patient_context: dict[str, Any] | None,
    ) -> Hypothesis:
        """Generate H2: the most dangerous mimic from the safety knowledge base."""
        mimics = DANGEROUS_MIMICS.get(presentation, [])

        if mimics:
            # Select the first (most dangerous) mimic
            top_mimic = mimics[0]
            return Hypothesis(
                diagnosis=top_mimic["mimic"],
                hypothesis_type="dangerous_mimic",
                rationale=top_mimic["reason"],
                key_features=[f"Mimic of: {presentation}"],
                confidence=min(0.65, max(0.15, 0.2 + (len(symptoms) * 0.08))),  # Dynamic based on symptom count
            )

        # Deterministic safety default when no presentation mapping exists.
        return Hypothesis(
            diagnosis=f"critical differential for {presentation}",
            hypothesis_type="dangerous_mimic",
            rationale="No specific dangerous mimic identified in safety knowledge base. Manual review recommended.",
            key_features=symptoms,
            confidence=0.15,
        )

    def _extract_likely_diagnosis(
        self,
        chunks: list[dict[str, Any]],
        symptoms: list[str],
    ) -> str:
        """Extract the most likely diagnosis from retrieved evidence chunks."""
        text = " ".join(c.get("text", "") for c in chunks[:3]).lower()
        anchor_terms = [
            "diagnosis",
            "diagnosed with",
            "consistent with",
            "suggestive of",
            "indicative of",
            "findings suggest",
        ]
        for term in anchor_terms:
            idx = text.find(term)
            if idx < 0:
                continue
            after = text[idx + len(term) : idx + len(term) + 120]
            tokens = tokenize_words(after, min_len=2)
            if tokens:
                return " ".join(tokens[:6]).strip()

        return "undetermined"

    def _find_key_sentence(
        self, text: str, h1_name: str, h2_name: str
    ) -> str:
        """Find the most discriminative sentence in a document."""
        sentences = split_sentences(text)
        if not sentences:
            return ""

        h1_lower = h1_name.lower()
        h2_lower = h2_name.lower()

        best_sentence = ""
        best_relevance = -1.0

        for sentence in sentences:
            s_lower = sentence.lower()
            relevance = 0.0

            # Direct mention of either hypothesis
            if h1_lower in s_lower:
                relevance += 2.0
            if h2_lower in s_lower:
                relevance += 2.0

            # Discriminative language
            discriminative_terms = [
                "distinguish", "differentiate", "rule out", "rule in",
                "unlike", "in contrast", "whereas", "however",
                "compared to", "not consistent with", "excludes",
                "confirms", "supports", "suggests",
            ]
            for term in discriminative_terms:
                if term in s_lower:
                    relevance += 1.0

            if relevance > best_relevance:
                best_relevance = relevance
                best_sentence = sentence.strip()

        return best_sentence[:500]  # Cap length

    def _build_summary(
        self,
        suspected: Hypothesis,
        dangerous_mimic: Hypothesis,
        scored: list[ScoredDocument],
        alerts: list[ScoredDocument],
    ) -> str:
        """Build a human-readable summary of the hypothesis comparison."""
        supporting = sum(1 for d in scored if d.verdict == "supports_suspected")
        opposing = sum(1 for d in scored if d.verdict == "supports_mimic")
        ambiguous = sum(1 for d in scored if d.verdict == "ambiguous")

        parts = [
            f"H1 (Suspected): {suspected.diagnosis} (confidence: {suspected.confidence:.2f})",
            f"H2 (Dangerous Mimic): {dangerous_mimic.diagnosis} — {dangerous_mimic.rationale}",
            f"Evidence: {supporting} documents support H1, {opposing} support H2, {ambiguous} ambiguous.",
        ]

        if alerts:
            parts.append(
                f"SAFETY ALERT: {len(alerts)} document(s) support the dangerous mimic. "
                f"Clinical review recommended before ruling out {dangerous_mimic.diagnosis}."
            )

        return " | ".join(parts)
