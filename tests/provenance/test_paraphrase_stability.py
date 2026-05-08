"""Unit tests for the Paraphrase Stability Analyzer."""

from __future__ import annotations

import json
from unittest.mock import MagicMock

import numpy as np
import pytest

from src.diagnostic_rag.provenance.paraphrase_stability import (
    ParaphraseResult,
    ParaphraseStabilityAnalyzer,
    ParaphraseStabilityReport,
)


# --- Fixtures ---


def _make_llm_engine(paraphrases: list[str] | None = None):
    """Create a mock LLMEngine that returns a JSON array of paraphrases."""
    engine = MagicMock()
    if paraphrases is None:
        paraphrases = [
            "What causes chest pain with shortness of breath?",
            "Why do I have chest pain and dyspnea?",
            "What are the reasons for thoracic pain with breathing difficulty?",
            "What leads to chest discomfort and breathlessness?",
            "What is behind chest pain accompanied by dyspnea?",
        ]
    # NOTE: The paraphrase prompt prefills "[" as the last assistant
    # token so the model naturally continues with JSON content. The mock
    # therefore returns content WITHOUT a leading "[" — matching what
    # the real model produces after the prefill.
    full_json = json.dumps(paraphrases)
    assert full_json.startswith("[")
    engine.generate_from_prompt.return_value = {
        "answer": full_json[1:],  # strip the leading "["
        "prompt_tokens": 100,
        "completion_tokens": 50,
        "latency_ms": 200.0,
    }
    return engine


def _make_knowledge_retriever(chunk_ids_per_query: dict[str, list[str]] | None = None):
    """Create a mock KnowledgeRetriever that returns chunk dicts."""
    retriever = MagicMock()

    default_ids = ["c1", "c2", "c3", "c4", "c5"]

    def _search(query: str, top_k: int = 5):
        if chunk_ids_per_query and query in chunk_ids_per_query:
            ids = chunk_ids_per_query[query]
        else:
            ids = default_ids[:top_k]
        return [{"chunk_id": cid, "title": f"Title {cid}", "text": f"Text {cid}"} for cid in ids]

    retriever.search.side_effect = _search
    return retriever


# --- Tests ---


class TestParaphraseStabilityAnalyzerInit:
    """Tests for initialization."""

    def test_stores_engines(self):
        llm = _make_llm_engine()
        retriever = _make_knowledge_retriever()
        analyzer = ParaphraseStabilityAnalyzer(llm, retriever)
        assert analyzer._llm_engine is llm
        assert analyzer._knowledge_retriever is retriever


class TestParaphraseStabilityAnalyzerAttribute:
    """Tests for the attribute method."""

    def test_returns_report_with_correct_structure(self):
        llm = _make_llm_engine()
        retriever = _make_knowledge_retriever()
        analyzer = ParaphraseStabilityAnalyzer(llm, retriever)

        report = analyzer.attribute(
            query="chest pain with dyspnea",
            baseline_chunk_ids=["c1", "c2", "c3", "c4", "c5"],
            top_k=5,
            paraphrase_count=5,
            seed=42,
        )

        assert isinstance(report, ParaphraseStabilityReport)
        assert len(report.paraphrases) == 5
        assert report.seed == 42
        assert report.paraphrase_count == 5
        assert report.latency_ms > 0.0

    def test_perfect_stability_when_retrieval_identical(self):
        """When all paraphrases return the same chunks, stability should be 1.0."""
        llm = _make_llm_engine()
        retriever = _make_knowledge_retriever()
        analyzer = ParaphraseStabilityAnalyzer(llm, retriever)

        report = analyzer.attribute(
            query="chest pain",
            baseline_chunk_ids=["c1", "c2", "c3", "c4", "c5"],
            top_k=5,
        )

        assert report.mean_jaccard == 1.0
        assert report.mean_kendall_tau == pytest.approx(1.0, abs=1e-10)
        assert report.retrieval_stability_score == pytest.approx(1.0, abs=1e-10)
        for p in report.paraphrases:
            assert p.new_chunk_ids == []

    def test_low_stability_when_retrieval_differs(self):
        """When paraphrases return completely different chunks, stability should be low."""
        paraphrases = ["para1", "para2", "para3"]
        llm = _make_llm_engine(paraphrases)
        chunk_map = {
            "para1": ["x1", "x2", "x3"],
            "para2": ["y1", "y2", "y3"],
            "para3": ["z1", "z2", "z3"],
        }
        retriever = _make_knowledge_retriever(chunk_map)
        analyzer = ParaphraseStabilityAnalyzer(llm, retriever)

        report = analyzer.attribute(
            query="test query",
            baseline_chunk_ids=["c1", "c2", "c3"],
            top_k=3,
            paraphrase_count=3,
        )

        assert report.mean_jaccard == 0.0
        assert report.retrieval_stability_score < 0.5

    def test_raises_runtime_error_on_invalid_json(self):
        """Should raise RuntimeError when LLM returns unparseable output."""
        llm = MagicMock()
        llm.generate_from_prompt.return_value = {
            # Prefilled "[" is prepended by the code; this raw answer
            # has no "[" so combined parse is "[This is not JSON at all"
            # which is unparseable.
            "answer": "This is not JSON at all",
            "prompt_tokens": 10,
            "completion_tokens": 5,
            "latency_ms": 50.0,
        }
        retriever = _make_knowledge_retriever()
        analyzer = ParaphraseStabilityAnalyzer(llm, retriever)

        with pytest.raises(RuntimeError, match="LLM returned 0 valid paraphrases"):
            analyzer.attribute(
                query="test",
                baseline_chunk_ids=["c1"],
                top_k=5,
            )

    def test_raises_runtime_error_on_fewer_than_2_paraphrases(self):
        """Should raise RuntimeError when LLM returns only 1 paraphrase."""
        llm = _make_llm_engine(["only one"])
        retriever = _make_knowledge_retriever()
        analyzer = ParaphraseStabilityAnalyzer(llm, retriever)

        with pytest.raises(RuntimeError, match="LLM returned 1 valid paraphrases"):
            analyzer.attribute(
                query="test",
                baseline_chunk_ids=["c1"],
                top_k=5,
            )

    def test_prompt_template_contains_required_placeholders(self):
        """The prompt template should format correctly with n and query."""
        prompt = ParaphraseStabilityAnalyzer._PROMPT_TEMPLATE.format(
            n=5, query="test query"
        )
        assert "exactly 5 paraphrases" in prompt
        assert "test query" in prompt
        # ChatML format for Qwen3.6 with the prefilled "[" as last token.
        assert "<|im_start|>" in prompt
        assert "<|im_end|>" in prompt
        assert prompt.rstrip().endswith("[")

    def test_calls_llm_with_correct_params(self):
        llm = _make_llm_engine()
        retriever = _make_knowledge_retriever()
        analyzer = ParaphraseStabilityAnalyzer(llm, retriever)

        analyzer.attribute(
            query="chest pain",
            baseline_chunk_ids=["c1", "c2"],
            top_k=5,
            paraphrase_count=5,
            seed=0,
        )

        llm.generate_from_prompt.assert_called_once()
        call_kwargs = llm.generate_from_prompt.call_args
        assert call_kwargs[1]["max_tokens"] == 2048 or call_kwargs[0][1] == 2048
        assert call_kwargs[1]["temperature"] == 0.0 or call_kwargs[0][2] == 0.0

    def test_calls_retriever_for_each_paraphrase(self):
        paraphrases = ["p1", "p2", "p3"]
        llm = _make_llm_engine(paraphrases)
        retriever = _make_knowledge_retriever()
        analyzer = ParaphraseStabilityAnalyzer(llm, retriever)

        analyzer.attribute(
            query="test",
            baseline_chunk_ids=["c1", "c2"],
            top_k=5,
            paraphrase_count=3,
        )

        assert retriever.search.call_count == 3

    def test_new_chunk_ids_computed_correctly(self):
        """new_chunk_ids should be chunks in paraphrase but not in baseline."""
        paraphrases = ["p1", "p2"]
        llm = _make_llm_engine(paraphrases)
        chunk_map = {
            "p1": ["c1", "c2", "c_new1"],
            "p2": ["c1", "c_new2", "c_new3"],
        }
        retriever = _make_knowledge_retriever(chunk_map)
        analyzer = ParaphraseStabilityAnalyzer(llm, retriever)

        report = analyzer.attribute(
            query="test",
            baseline_chunk_ids=["c1", "c2", "c3"],
            top_k=3,
            paraphrase_count=2,
        )

        assert report.paraphrases[0].new_chunk_ids == ["c_new1"]
        assert report.paraphrases[1].new_chunk_ids == sorted(["c_new2", "c_new3"])

    def test_retrieval_stability_score_clamped_to_01(self):
        """Score should always be in [0, 1]."""
        llm = _make_llm_engine()
        retriever = _make_knowledge_retriever()
        analyzer = ParaphraseStabilityAnalyzer(llm, retriever)

        report = analyzer.attribute(
            query="test",
            baseline_chunk_ids=["c1", "c2", "c3", "c4", "c5"],
            top_k=5,
        )

        assert 0.0 <= report.retrieval_stability_score <= 1.0

    def test_handles_json_embedded_in_text(self):
        """Should extract JSON array even with trailing commentary.

        The prompt prefills ``[`` so the model continues with JSON
        content. It may append commentary after the closing ``]`` —
        this test covers that common case.
        """
        llm = MagicMock()
        llm.generate_from_prompt.return_value = {
            # Model continues from the prefilled "[" with valid JSON
            # then adds trailing commentary after "]".
            "answer": '"para one", "para two", "para three"]\nThose should work.',
            "prompt_tokens": 10,
            "completion_tokens": 20,
            "latency_ms": 100.0,
        }
        retriever = _make_knowledge_retriever()
        analyzer = ParaphraseStabilityAnalyzer(llm, retriever)

        report = analyzer.attribute(
            query="test",
            baseline_chunk_ids=["c1", "c2"],
            top_k=5,
            paraphrase_count=3,
        )

        assert len(report.paraphrases) == 3


class TestKendallTau:
    """Tests for the static _compute_kendall_tau method."""

    def test_identical_lists_return_1(self):
        tau = ParaphraseStabilityAnalyzer._compute_kendall_tau(
            ["a", "b", "c"], ["a", "b", "c"]
        )
        assert tau == 1.0

    def test_reversed_lists_return_negative(self):
        tau = ParaphraseStabilityAnalyzer._compute_kendall_tau(
            ["a", "b", "c"], ["c", "b", "a"]
        )
        assert tau < 0.0

    def test_single_element_returns_1(self):
        tau = ParaphraseStabilityAnalyzer._compute_kendall_tau(["a"], ["a"])
        assert tau == 1.0

    def test_disjoint_lists_use_tail_ranks(self):
        """Completely disjoint lists should still compute a valid tau."""
        tau = ParaphraseStabilityAnalyzer._compute_kendall_tau(
            ["a", "b", "c"], ["x", "y", "z"]
        )
        # All items get tail rank in the other list, so tau should be defined
        assert -1.0 <= tau <= 1.0

    def test_partial_overlap(self):
        tau = ParaphraseStabilityAnalyzer._compute_kendall_tau(
            ["a", "b", "c", "d"], ["a", "c", "e", "f"]
        )
        assert -1.0 <= tau <= 1.0


class TestDataclasses:
    """Tests for frozen dataclass behavior."""

    def test_paraphrase_result_is_frozen(self):
        r = ParaphraseResult(
            paraphrase_text="test",
            jaccard=0.5,
            kendall_tau=0.3,
            new_chunk_ids=["c1"],
        )
        with pytest.raises(Exception):
            r.jaccard = 0.9  # type: ignore

    def test_report_is_frozen(self):
        report = ParaphraseStabilityReport(
            paraphrases=[],
            retrieval_stability_score=0.8,
            mean_jaccard=0.7,
            mean_kendall_tau=0.6,
            seed=0,
            paraphrase_count=5,
            latency_ms=100.0,
        )
        with pytest.raises(Exception):
            report.seed = 1  # type: ignore
