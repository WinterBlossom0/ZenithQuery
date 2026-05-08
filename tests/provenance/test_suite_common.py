"""Unit tests for the shared explainability suite helpers."""

from __future__ import annotations

import time

import numpy as np

from src.diagnostic_rag.provenance._suite_common import (
    _safe_encode,
    _timed,
    build_context_repr,
)


class TestBuildContextRepr:
    """Tests for build_context_repr."""

    def test_empty_chunks_returns_empty_string(self):
        assert build_context_repr([]) == ""

    def test_single_chunk_under_cap(self):
        chunks = [{"text": "hello world"}]
        assert build_context_repr(chunks) == "hello world"

    def test_multiple_chunks_concatenated_in_order(self):
        chunks = [{"text": "first "}, {"text": "second "}, {"text": "third"}]
        assert build_context_repr(chunks) == "first second third"

    def test_truncation_at_cap_chars(self):
        chunks = [{"text": "abcde"}, {"text": "fghij"}]
        result = build_context_repr(chunks, cap_chars=7)
        assert result == "abcdefg"
        assert len(result) == 7

    def test_truncation_mid_chunk(self):
        chunks = [{"text": "abc"}, {"text": "defgh"}]
        result = build_context_repr(chunks, cap_chars=5)
        assert result == "abcde"

    def test_exact_cap_boundary(self):
        chunks = [{"text": "abc"}, {"text": "de"}]
        result = build_context_repr(chunks, cap_chars=5)
        assert result == "abcde"

    def test_default_cap_is_8192(self):
        # A chunk larger than 8192 should be truncated
        chunks = [{"text": "x" * 10000}]
        result = build_context_repr(chunks)
        assert len(result) == 8192

    def test_stops_after_cap_reached(self):
        chunks = [{"text": "abc"}, {"text": "def"}, {"text": "ghi"}]
        result = build_context_repr(chunks, cap_chars=6)
        # First chunk (3) + second chunk truncated to 3 = "abcdef"
        assert result == "abcdef"


class TestSafeEncode:
    """Tests for _safe_encode."""

    def test_flattens_2d_to_1d(self):
        class FakeEngine:
            def encode_query(self, text: str) -> np.ndarray:
                return np.array([[1.0, 2.0, 3.0]])

        engine = FakeEngine()
        result = _safe_encode(engine, "test")
        assert result.shape == (3,)
        np.testing.assert_array_equal(result, [1.0, 2.0, 3.0])

    def test_already_1d_stays_1d(self):
        class FakeEngine:
            def encode_query(self, text: str) -> np.ndarray:
                return np.array([4.0, 5.0])

        engine = FakeEngine()
        result = _safe_encode(engine, "test")
        assert result.shape == (2,)
        np.testing.assert_array_equal(result, [4.0, 5.0])

    def test_returns_numpy_array(self):
        class FakeEngine:
            def encode_query(self, text: str) -> np.ndarray:
                return np.zeros((1, 768))

        engine = FakeEngine()
        result = _safe_encode(engine, "hello")
        assert isinstance(result, np.ndarray)
        assert result.ndim == 1
        assert result.shape == (768,)


class TestTimed:
    """Tests for _timed."""

    def test_returns_result_and_latency(self):
        result, latency_ms = _timed(lambda: 42)
        assert result == 42
        assert latency_ms >= 0.0

    def test_latency_is_in_milliseconds(self):
        def slow_fn():
            time.sleep(0.05)  # 50ms
            return "done"

        result, latency_ms = _timed(slow_fn)
        assert result == "done"
        # Should be at least 40ms (allowing some scheduling jitter)
        assert latency_ms >= 40.0
        # Should be less than 200ms (generous upper bound)
        assert latency_ms < 200.0

    def test_propagates_exceptions(self):
        def failing_fn():
            raise ValueError("boom")

        try:
            _timed(failing_fn)
            assert False, "Should have raised"
        except ValueError as e:
            assert str(e) == "boom"
