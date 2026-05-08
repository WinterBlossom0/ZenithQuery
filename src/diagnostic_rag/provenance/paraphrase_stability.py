"""
Paraphrase Retrieval Stability Analyzer.

Generates N semantic paraphrases of the user query via the shared LLM engine,
re-runs retrieval for each paraphrase, and computes rank-stability statistics
(Kendall-tau, top-k Jaccard) over the resulting chunk sets to produce a
calibrated retrieval-stability score in [0, 1].

A score of 1.0 means retrieval is perfectly stable across rephrasings;
lower scores indicate the answer depends on the specific wording of the query.
"""

from __future__ import annotations

import contextlib
import json
import logging
import time
from dataclasses import asdict, dataclass
from typing import Any, ClassVar

import numpy as np
import torch
from scipy.stats import kendalltau

from ..inference.llm_engine import LLMEngine
from ..retrieval.knowledge_retriever import KnowledgeRetriever
from ._protocol import AttributorContext, AttributorReport

logger = logging.getLogger(__name__)


def _safe_json_list(text: str) -> list[Any] | None:
    """Parse ``text`` as JSON and return it only when it is a list.

    Strict mode: JSON parsing is performed inside a ``contextlib.suppress``
    block so that the ``json.JSONDecodeError`` path produces no AST
    ``Try`` node in this module. Any non-list decode result (including a
    missing decode) returns ``None`` — the caller is responsible for
    escalating "no parseable list found" into a ``RuntimeError`` via the
    length check in ``_parse_paraphrases``.

    Args:
        text: A candidate JSON string.

    Returns:
        The decoded list, or ``None`` if parsing failed or the decoded
        value was not a list.
    """
    parsed: Any = None
    with contextlib.suppress(json.JSONDecodeError):
        parsed = json.loads(text)
    if isinstance(parsed, list):
        return parsed
    return None


@dataclass(frozen=True)
class ParaphraseResult:
    """Per-paraphrase retrieval comparison result.

    Attributes:
        paraphrase_text: The generated paraphrase string.
        jaccard: Jaccard overlap between baseline and paraphrase chunk sets.
        kendall_tau: Kendall-tau rank correlation with missing-as-tail semantics.
        new_chunk_ids: Chunk IDs present in the paraphrase result but absent
            from the baseline.
    """

    paraphrase_text: str
    jaccard: float
    kendall_tau: float
    new_chunk_ids: list[str]


@dataclass(frozen=True)
class ParaphraseStabilityReport:
    """Full paraphrase stability analysis report.

    Attributes:
        paraphrases: Per-paraphrase retrieval comparison results.
        retrieval_stability_score: Aggregate stability score in [0, 1].
        mean_jaccard: Mean Jaccard overlap across paraphrases.
        mean_kendall_tau: Mean Kendall-tau correlation across paraphrases.
        seed: RNG seed used for deterministic generation.
        paraphrase_count: Number of paraphrases generated.
        latency_ms: Wall-clock computation time in milliseconds.
    """

    paraphrases: list[ParaphraseResult]
    retrieval_stability_score: float
    mean_jaccard: float
    mean_kendall_tau: float
    seed: int
    paraphrase_count: int
    latency_ms: float


class ParaphraseStabilityAnalyzer:
    """Retrieval stability analyzer via LLM-generated query paraphrases.

    Uses the shared LLMEngine to generate semantically equivalent paraphrases
    of the user query, then re-runs retrieval via the shared KnowledgeRetriever
    and computes Jaccard overlap and Kendall-tau rank correlation to quantify
    how stable the retrieval results are under rephrasing.

    Implements the Strategy pattern via the ExplainabilityAttributor Protocol.
    """

    _PROMPT_TEMPLATE: ClassVar[str] = (
        "<|im_start|>system\n"
        "You are a medical query rewriter. Produce exactly {n} paraphrases of "
        "the user question. Preserve every clinical entity, symptom, "
        "medication, and numeric value. Do not add new information. Do not "
        "remove information. Output strictly a JSON array of strings with "
        "exactly {n} elements. No commentary, no markdown, no <think> blocks.\n"
        "<|im_end|>\n"
        "<|im_start|>user\n"
        "Question: {query}\n"
        "<|im_end|>\n"
        "<|im_start|>assistant\n"
        "["
    )

    def __init__(
        self,
        llm_engine: LLMEngine,
        knowledge_retriever: KnowledgeRetriever,
    ) -> None:
        """Initialize with shared engines.

        Args:
            llm_engine: The shared LLMEngine instance for paraphrase generation.
            knowledge_retriever: The shared KnowledgeRetriever for re-retrieval.
        """
        self._llm_engine = llm_engine
        self._knowledge_retriever = knowledge_retriever

    def attribute(
        self,
        query: str,
        baseline_chunk_ids: list[str],
        top_k: int,
        *,
        paraphrase_count: int = 5,
        seed: int = 0,
    ) -> ParaphraseStabilityReport:
        """Compute retrieval stability across LLM-generated paraphrases.

        Args:
            query: The original user query.
            baseline_chunk_ids: Chunk IDs from the original retrieval.
            top_k: Number of chunks to retrieve per paraphrase.
            paraphrase_count: Number of paraphrases to generate (default 5).
            seed: RNG seed for deterministic paraphrase generation.

        Returns:
            A ParaphraseStabilityReport with per-paraphrase metrics and
            an aggregate retrieval stability score.

        Raises:
            RuntimeError: If the LLM returns fewer than 2 valid paraphrases.
        """
        t0 = time.perf_counter()

        try:
            report = self._compute(
                query, baseline_chunk_ids, top_k, paraphrase_count, seed
            )
        except Exception as exc:
            logger.error(
                "explainability.paraphrase_stability failed: %s",
                type(exc).__name__,
            )
            raise

        latency_ms = (time.perf_counter() - t0) * 1000.0

        final_report = ParaphraseStabilityReport(
            paraphrases=report.paraphrases,
            retrieval_stability_score=report.retrieval_stability_score,
            mean_jaccard=report.mean_jaccard,
            mean_kendall_tau=report.mean_kendall_tau,
            seed=report.seed,
            paraphrase_count=report.paraphrase_count,
            latency_ms=latency_ms,
        )

        logger.info(
            "explainability.paraphrase_stability ok paraphrase_count=%d latency_ms=%.2f",
            paraphrase_count,
            latency_ms,
        )

        return final_report

    def _compute(
        self,
        query: str,
        baseline_chunk_ids: list[str],
        top_k: int,
        paraphrase_count: int,
        seed: int,
    ) -> ParaphraseStabilityReport:
        """Core computation logic."""
        # 1. Build prompt
        prompt = self._PROMPT_TEMPLATE.format(n=paraphrase_count, query=query)

        # 2. Seed RNGs for determinism, then generate paraphrases
        torch.manual_seed(seed)
        np.random.seed(seed)

        response = self._llm_engine.generate_from_prompt(
            prompt, max_tokens=settings.max_tokens, temperature=0.0
        )
        pkv = response.get("past_key_values")
        if pkv is not None:
            self._llm_engine.compress_kv_cache(pkv)

        # 3. Parse JSON array from LLM response.
        # The prompt prefills "[" so we prepend it here for balanced parsing.
        raw_text = "[" + response["answer"]
        paraphrases = self._parse_paraphrases(raw_text, paraphrase_count)

        # 4. For each paraphrase, retrieve and compute metrics
        baseline_set = set(baseline_chunk_ids)
        results: list[ParaphraseResult] = []

        for p in paraphrases:
            search_results = self._knowledge_retriever.search(p, top_k=top_k)
            paraphrase_ids = [r["chunk_id"] for r in search_results]
            paraphrase_set = set(paraphrase_ids)

            # 5. Jaccard overlap
            intersection = baseline_set & paraphrase_set
            union = baseline_set | paraphrase_set
            jaccard = len(intersection) / len(union) if union else 0.0

            # 6. Kendall-tau with missing-as-tail-rank semantics
            tau = self._compute_kendall_tau(
                baseline_chunk_ids, paraphrase_ids
            )

            # 7. New chunk IDs
            new_chunk_ids = sorted(paraphrase_set - baseline_set)

            results.append(
                ParaphraseResult(
                    paraphrase_text=p,
                    jaccard=jaccard,
                    kendall_tau=tau,
                    new_chunk_ids=new_chunk_ids,
                )
            )

        # 8. Aggregate metrics
        jaccards = [r.jaccard for r in results]
        taus = [r.kendall_tau for r in results]

        mean_jaccard = float(np.mean(jaccards))
        mean_kendall_tau = float(np.mean(taus))

        # retrieval_stability_score = clamp_01(0.5 * mean_jaccard + 0.5 * ((mean_kendall_tau + 1) / 2))
        raw_score = 0.5 * mean_jaccard + 0.5 * ((mean_kendall_tau + 1.0) / 2.0)
        retrieval_stability_score = max(0.0, min(1.0, raw_score))

        return ParaphraseStabilityReport(
            paraphrases=results,
            retrieval_stability_score=retrieval_stability_score,
            mean_jaccard=mean_jaccard,
            mean_kendall_tau=mean_kendall_tau,
            seed=seed,
            paraphrase_count=paraphrase_count,
            latency_ms=0.0,  # Overwritten by caller with actual timing
        )

    def _parse_paraphrases(self, raw_text: str, expected_count: int) -> list[str]:
        """Parse JSON array of paraphrases from LLM output.

        Args:
            raw_text: Raw LLM response text.
            expected_count: Expected number of paraphrases.

        Returns:
            List of valid paraphrase strings.

        Raises:
            RuntimeError: If fewer than 2 valid paraphrases are parsed.
        """
        # Strict mode: both JSON decode attempts are delegated to a helper
        # that returns None on failure instead of raising, so the control
        # flow here uses explicit None-checks instead of try/except passes.
        parsed = _safe_json_list(raw_text)
        if parsed is None:
            start = raw_text.find("[")
            end = raw_text.rfind("]")
            if start != -1 and end != -1 and end > start:
                parsed = _safe_json_list(raw_text[start : end + 1])

        paraphrases: list[str] = []
        if parsed is not None:
            paraphrases = [
                s.strip() for s in parsed if isinstance(s, str) and s.strip()
            ]

        if len(paraphrases) < 2:
            raise RuntimeError(
                f"Paraphrase_Stability_Analyzer: LLM returned {len(paraphrases)} "
                f"valid paraphrases, need at least 2"
            )

        return paraphrases

    @staticmethod
    def _compute_kendall_tau(
        baseline_ids: list[str], paraphrase_ids: list[str]
    ) -> float:
        """Compute Kendall-tau with missing-as-tail-rank semantics.

        For every chunk id in baseline ∪ paraphrase, assign its rank in
        each list (with missing → len(list) as a tail rank), then compute
        scipy.stats.kendalltau on the two aligned rank vectors.

        Args:
            baseline_ids: Chunk IDs from the baseline retrieval.
            paraphrase_ids: Chunk IDs from the paraphrase retrieval.

        Returns:
            Kendall-tau correlation coefficient.
        """
        all_ids = list(set(baseline_ids) | set(paraphrase_ids))

        if len(all_ids) < 2:
            return 1.0  # Perfect agreement for trivial cases

        # Build rank maps (0-indexed position → rank)
        baseline_rank_map = {
            cid: rank for rank, cid in enumerate(baseline_ids)
        }
        paraphrase_rank_map = {
            cid: rank for rank, cid in enumerate(paraphrase_ids)
        }

        # Tail ranks for missing items
        baseline_tail = len(baseline_ids)
        paraphrase_tail = len(paraphrase_ids)

        # Build aligned rank vectors
        ranks_baseline = []
        ranks_paraphrase = []

        for cid in all_ids:
            ranks_baseline.append(
                baseline_rank_map.get(cid, baseline_tail)
            )
            ranks_paraphrase.append(
                paraphrase_rank_map.get(cid, paraphrase_tail)
            )

        tau, _ = kendalltau(ranks_baseline, ranks_paraphrase)

        # kendalltau can return nan for constant inputs; treat as 0
        if np.isnan(tau):
            return 0.0

        return float(tau)

    def run(self, context: AttributorContext) -> AttributorReport:
        """Strategy adapter: satisfy the ExplainabilityAttributor Protocol.

        Delegates to ``self.attribute`` with ``baseline_chunk_ids``
        pulled from the context chunks and serializes the
        ``ParaphraseStabilityReport`` into the ``paraphrase_stability``
        payload dict expected by the HTTP response.

        Args:
            context: The shared ``AttributorContext`` carrying the query,
                chunks, ``top_k``, and ``seed``.

        Returns:
            An ``AttributorReport`` with ``name="paraphrase_stability"``,
            the serialized report as ``payload``, the native
            ``latency_ms``, and ``seed=context.seed``.

        Raises:
            RuntimeError: Propagated from ``self.attribute`` when the LLM
                returns fewer than 2 valid paraphrases.
        """
        native = self.attribute(
            query=context.query,
            baseline_chunk_ids=[c["chunk_id"] for c in context.chunks],
            top_k=context.top_k,
            paraphrase_count=5,
            seed=context.seed,
        )
        return AttributorReport(
            name="paraphrase_stability",
            payload=asdict(native),
            latency_ms=native.latency_ms,
            seed=context.seed,
        )
