"""Grounding Metric — Jaccard-based medical term overlap between answer and evidence.

Measures how well the final LLM answer is grounded in the top retrieved
evidence by extracting medical terms (entities + dosages + measurements)
from both, then computing Jaccard similarity with a bigram boost for
numeric terms.

Algorithm:
    1. LLM extracts medical terms + numbers from the final answer.
    2. Take top K/8 chunks (highest-ranked evidence).
    3. LLM extracts medical terms + numbers from those chunks.
    4. Compute Jaccard similarity:
       - Terms WITHOUT numbers -> unigram Jaccard.
       - Terms WITH numbers (dosages like "500mg", "1/2 ml", "120/80") ->
         50% bigram Jaccard + 50% unigram Jaccard.
       - Final score = weighted combination of both pools.

No training required. Uses the shared LLMEngine for extraction.
"""

from __future__ import annotations

import re
import logging
from dataclasses import dataclass
from typing import Any

from ..core.settings import settings

logger = logging.getLogger(__name__)

# Regex to detect numeric content in a term (dosages, measurements, vitals)
_HAS_NUMBER = re.compile(r"\d")

# Strip anything that isn't alphanumeric, whitespace, or forward-slash.
# The LLM prompt instructs root/stem forms directly, so no separate
# stemmer is needed here.
_PUNCT = re.compile(r"[^\w\s/]")


def _clean_terms(raw: list) -> set:
    """Clean a raw list of LLM-extracted terms.

    The LLM prompt already instructs stem/root forms and no punctuation,
    so this function only needs to: lowercase, strip stray punctuation,
    and discard empty strings.

    Args:
        raw: List of strings as returned by the LLM JSON array.

    Returns:
        Set of cleaned term strings.
    """
    out: set = set()
    for term in raw:
        if not isinstance(term, str):
            continue
        term = _PUNCT.sub("", term.strip().lower()).strip()
        if term:
            out.add(term)
    return out


@dataclass(frozen=True)
class GroundingResult:
    """Result of the grounding metric computation.

    Attributes:
        score: Final grounding score (0.0 to 1.0).
        unigram_jaccard: Jaccard on non-numeric terms.
        numeric_jaccard: Blended bigram+unigram Jaccard on numeric terms.
        answer_term_count: Number of medical terms extracted from the answer.
        chunk_term_count: Number of medical terms extracted from top chunks.
        top_chunk_count: Number of chunks used (K/8).
    """

    score: float
    unigram_jaccard: float
    numeric_jaccard: float
    answer_term_count: int
    chunk_term_count: int
    top_chunk_count: int


class GroundingMetric:
    """Jaccard-based grounding metric for medical RAG answers.

    Extracts medical terms from both the answer and the top-ranked
    evidence chunks, then computes overlap using unigram Jaccard for
    plain terms and a 50/50 bigram+unigram blend for numeric terms
    (dosages, measurements, vitals).

    Attributes:
        _llm: Shared LLMEngine for medical term extraction.
    """

    _EXTRACT_PROMPT = (
        "<|im_start|>system\n"
        "You are a strict medical entity extractor. "
        "Extract ALL medical terms, drug names, dosages, measurements, lab values, "
        "and vital signs from the text below. "
        "You MUST follow all of these rules:\n"
        "1. Output ONLY a JSON array of lowercase strings. No markdown, no explanation, nothing else.\n"
        "2. NO punctuation in any token whatsoever. Use only letters, digits, and forward-slash "
        "(e.g. write '500mg' not '500mg.' and '120/80mmhg' not '120/80 mmHg.').\n"
        "3. Use the ROOT or STEM form of every word — strip inflectional suffixes. "
        "Examples: write 'inflamm' not 'inflammation', 'neuropath' not 'neuropathy', "
        "'analges' not 'analgesic', 'diabet' not 'diabetic', 'osteoporos' not 'osteoporosis'.\n"
        "4. Keep numbers attached to their unit with no spaces (e.g. '500mg', '1/2ml', '120/80mmhg').\n"
        "5. Exclude all stopwords, articles, pronouns, conjunctions, prepositions, "
        "and non-medical general vocabulary.\n"
        "<|im_end|>\n"
        "<|im_start|>user\n"
        "Text: {text}\n"
        "<|im_end|>\n"
        "<|im_start|>assistant\n"
        "["
    )

    def __init__(self, llm_engine: LLMEngine) -> None:
        """Initialize with the shared LLM engine.

        Args:
            llm_engine: The shared LLMEngine for term extraction.
        """
        self._llm = llm_engine

    def compute(
        self,
        answer: str,
        chunks: list[dict[str, Any]],
        top_k: int,
    ) -> GroundingResult:
        """Compute the grounding score for an answer against top evidence.

        Args:
            answer: The final LLM-generated diagnostic answer.
            chunks: All retrieved chunks (ordered by relevance score descending).
            top_k: The retrieval depth used. Top K/8 chunks are used as
                the "best evidence" pool.

        Returns:
            A ``GroundingResult`` with the final score and component metrics.

        Raises:
            RuntimeError: If term extraction fails on either the answer
                or the chunks.
        """
        # Step 1: Determine top chunks — mirror the answer-generation pool.
        # The answer is generated from L = K/4 chunks; we ground against
        # the top L/2 of that pool (the highest-ranked half of what the
        # model actually saw when it produced the answer).
        L = max(1, top_k // 4)
        n_top = max(1, L // 2)
        top_chunks = chunks[:n_top]

        # Step 2: Extract medical terms from the answer
        answer_terms = self._extract_terms(answer)

        # Step 3: Extract medical terms from top chunks (concatenated)
        chunk_text = " ".join(c["text"] for c in top_chunks if c.get("text"))
        chunk_terms = self._extract_terms(chunk_text)

        # Step 4: Split into numeric and non-numeric pools
        answer_numeric = {t for t in answer_terms if _HAS_NUMBER.search(t)}
        answer_plain = answer_terms - answer_numeric
        chunk_numeric = {t for t in chunk_terms if _HAS_NUMBER.search(t)}
        chunk_plain = chunk_terms - chunk_numeric

        # Step 5: Compute Jaccard for plain terms (unigram only)
        unigram_jaccard = self._jaccard(answer_plain, chunk_plain)

        # Step 6: Compute blended Jaccard for numeric terms (50% uni + 50% bigram)
        if answer_numeric or chunk_numeric:
            uni_num = self._jaccard(answer_numeric, chunk_numeric)
            answer_bigrams = self._bigrams(answer_numeric)
            chunk_bigrams = self._bigrams(chunk_numeric)
            bi_num = self._jaccard(answer_bigrams, chunk_bigrams)
            numeric_jaccard = 0.5 * uni_num + 0.5 * bi_num
        else:
            numeric_jaccard = 0.0

        # Step 7: Final score — weighted by pool sizes
        total_answer = len(answer_plain) + len(answer_numeric)
        if total_answer == 0:
            score = 0.0
        else:
            plain_weight = len(answer_plain) / total_answer
            numeric_weight = len(answer_numeric) / total_answer
            score = plain_weight * unigram_jaccard + numeric_weight * numeric_jaccard

        return GroundingResult(
            score=round(score, 4),
            unigram_jaccard=round(unigram_jaccard, 4),
            numeric_jaccard=round(numeric_jaccard, 4),
            answer_term_count=len(answer_terms),
            chunk_term_count=len(chunk_terms),
            top_chunk_count=n_top,
        )

    def _extract_terms(self, text: str) -> set:
        """Extract medical terms from text via LLM, then normalise.

        Args:
            text: Input text to extract terms from.

        Returns:
            A set of normalised, stemmed, punctuation-free medical term strings.

        Raises:
            RuntimeError: If the LLM fails to produce a valid JSON array.
        """
        import json

        prompt = self._EXTRACT_PROMPT.format(text=text[:3000])  # Cap input
        result = self._llm.generate_from_prompt(prompt, max_tokens=settings.max_tokens)
        pkv = result.get("past_key_values")
        if pkv is not None:
            self._llm.compress_kv_cache(pkv)
        raw = "[" + result["answer"]

        # Find balanced array
        depth = 0
        end = -1
        for i, ch in enumerate(raw):
            if ch == "[":
                depth += 1
            elif ch == "]":
                depth -= 1
                if depth == 0:
                    end = i
                    break

        if end == -1:
            raise RuntimeError(
                "Strict Mode Violation: Grounding term extraction LLM "
                f"did not produce a closed JSON array. Raw: {raw[:200]}"
            )

        parsed = json.loads(raw[:end + 1])
        if not isinstance(parsed, list):
            raise RuntimeError(
                "Strict Mode Violation: Grounding term extraction did not "
                f"return a list: {type(parsed).__name__}"
            )

        return _clean_terms(parsed)

    @staticmethod
    def _jaccard(set_a: set, set_b: set) -> float:
        """Compute Jaccard similarity between two sets.

        Args:
            set_a: First set.
            set_b: Second set.

        Returns:
            Jaccard index (0.0 to 1.0). Returns 0.0 if both sets are empty.
        """
        if not set_a and not set_b:
            return 0.0
        intersection = set_a & set_b
        union = set_a | set_b
        return len(intersection) / len(union)

    @staticmethod
    def _bigrams(terms: set) -> set:
        """Generate character bigrams from a set of terms.

        Each term is split into overlapping 2-character pairs. This
        captures partial matches for numeric terms like "500mg" vs
        "500mg." or "1/2ml" vs "1/2 ml".

        Args:
            terms: Set of term strings.

        Returns:
            Set of bigram strings.
        """
        bigrams: set = set()
        for term in terms:
            clean = term.replace(" ", "")
            for i in range(len(clean) - 1):
                bigrams.add(clean[i:i + 2])
        return bigrams
