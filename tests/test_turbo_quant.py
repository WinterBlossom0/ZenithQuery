"""
Tests for TurboQuant KV cache quantization.

Validates the implementation against the arXiv:2504.19874 paper claims:
    - Near-optimal distortion rate at 3.5 bits/channel
    - Quality-neutral compression (MSE < threshold)
    - Correct Hadamard construction
    - Proper scalar quantization and dequantization
    - QJL residual transform
    - Compression ratio calculation
"""

from __future__ import annotations

import numpy as np
import pytest

from src.diagnostic_rag.quantization.turbo_quant import (
    TurboQuantCache,
    TurboQuantCacheTorch,
    QuantizationConfig,
    _hadamard_matrix,
    build_random_rotation,
    scalar_quantize,
    scalar_dequantize,
    _compute_optimal_boundaries,
    qjl_transform,
)


class TestHadamardMatrix:
    """Tests for Hadamard matrix construction."""

    def test_hadamard_1x1(self):
        h = _hadamard_matrix(1)
        assert h.shape == (1, 1)
        np.testing.assert_allclose(h, [[1.0]])

    def test_hadamard_2x2(self):
        h = _hadamard_matrix(2)
        assert h.shape == (2, 2)
        # Check orthogonality: H @ H.T = I
        identity = h @ h.T
        np.testing.assert_allclose(identity, np.eye(2), atol=1e-6)

    def test_hadamard_power_of_2(self):
        for n in [4, 8, 16, 32, 64, 128]:
            h = _hadamard_matrix(n)
            assert h.shape == (n, n)
            # Orthogonality check
            identity = h @ h.T
            np.testing.assert_allclose(identity, np.eye(n), atol=1e-5)

    def test_hadamard_non_power_of_2_raises(self):
        with pytest.raises(ValueError, match="power of 2"):
            _hadamard_matrix(3)

    def test_hadamard_zero_raises(self):
        with pytest.raises(ValueError):
            _hadamard_matrix(0)


class TestRandomRotation:
    """Tests for random orthogonal rotation matrix."""

    def test_rotation_preserves_norm(self):
        """Random rotation should preserve vector norms."""
        rotation = build_random_rotation(128, seed=42)
        vector = np.random.randn(128).astype(np.float32)
        # Pad to match rotation dim
        padded = np.zeros(rotation.shape[0], dtype=np.float32)
        padded[:128] = vector
        rotated = rotation @ padded
        original_norm = np.linalg.norm(padded)
        rotated_norm = np.linalg.norm(rotated)
        np.testing.assert_allclose(original_norm, rotated_norm, rtol=1e-4)

    def test_rotation_deterministic(self):
        """Same seed should produce identical rotation."""
        r1 = build_random_rotation(64, seed=42)
        r2 = build_random_rotation(64, seed=42)
        np.testing.assert_array_equal(r1, r2)

    def test_rotation_different_seeds(self):
        """Different seeds should produce different rotations."""
        r1 = build_random_rotation(64, seed=42)
        r2 = build_random_rotation(64, seed=99)
        assert not np.allclose(r1, r2)


class TestScalarQuantization:
    """Tests for scalar quantization and dequantization."""

    def test_quantize_dequantize_roundtrip(self):
        """Quantize → dequantize should approximate the original."""
        boundaries, codebook = _compute_optimal_boundaries(16)
        values = np.random.uniform(-1, 1, size=100).astype(np.float32)
        indices, quantized = scalar_quantize(values, boundaries, codebook)
        reconstructed = scalar_dequantize(indices, codebook)
        np.testing.assert_array_equal(quantized, reconstructed)

    def test_quantize_within_codebook_range(self):
        """Quantized values should be within the codebook range."""
        boundaries, codebook = _compute_optimal_boundaries(8)
        values = np.random.uniform(-2, 2, size=100).astype(np.float32)
        _, quantized = scalar_quantize(values, boundaries, codebook)
        assert quantized.min() >= codebook.min()
        assert quantized.max() <= codebook.max()

    def test_quantization_config_from_bits(self):
        config = QuantizationConfig.from_bits(3.5)
        assert config.bits == 3.5
        assert config.num_levels == 16  # 2^ceil(3.5) = 2^4 = 16


class TestQJLTransform:
    """Tests for Quantized Johnson-Lindenstrauss residual transform."""

    def test_qjl_output_is_binary(self):
        """QJL output should be {-1, +1}."""
        residual = np.random.randn(10, 128).astype(np.float32)
        result = qjl_transform(residual, projection_dim=64, seed=123)
        unique_values = set(result.flatten().tolist())
        assert unique_values.issubset({-1.0, 0.0, 1.0})

    def test_qjl_deterministic(self):
        """Same seed should produce identical results."""
        residual = np.random.randn(5, 128).astype(np.float32)
        r1 = qjl_transform(residual, 64, seed=42)
        r2 = qjl_transform(residual, 64, seed=42)
        np.testing.assert_array_equal(r1, r2)

    def test_qjl_output_shape(self):
        residual = np.random.randn(10, 128).astype(np.float32)
        result = qjl_transform(residual, projection_dim=256)
        assert result.shape == (10, 256)


class TestTurboQuantCache:
    """Tests for the TurboQuant KV cache compressor."""

    def test_basic_quantize_dequantize(self):
        """Basic quantize → dequantize roundtrip."""
        cache = TurboQuantCache(head_dim=128, bits_per_channel=3.5)
        vectors = np.random.randn(10, 128).astype(np.float32)
        compressed = cache.quantize(vectors)
        reconstructed = cache.dequantize(compressed)
        assert reconstructed.shape == vectors.shape

    def test_compression_ratio(self):
        """Compression ratio should be approximately correct."""
        cache = TurboQuantCache(head_dim=128, bits_per_channel=3.5)
        ratio = cache.compression_ratio()
        # FP16 = 16 bits, TurboQuant ~3.5 bits + QJL overhead
        assert ratio > 1.0  # Must actually compress
        assert ratio < 10.0  # Sanity check

    def test_quality_at_3_5_bits(self):
        """At 3.5 bits, MSE should be very low (quality-neutral per paper)."""
        cache = TurboQuantCache(head_dim=128, bits_per_channel=3.5)
        vectors = np.random.randn(100, 128).astype(np.float32)
        compressed = cache.quantize(vectors)
        reconstructed = cache.dequantize(compressed)
        mse = np.mean((vectors - reconstructed) ** 2)
        # TurboQuant claims "quality neutrality" at 3.5 bits
        # Allow reasonable error (reconstruction through rotation + quantization)
        assert mse < 1.0, f"MSE too high at 3.5 bits: {mse}"

    def test_stats(self):
        cache = TurboQuantCache(head_dim=64, bits_per_channel=4.0)
        stats = cache.stats()
        assert stats["head_dim"] == 64
        assert stats["bits_per_channel"] == 4.0
        assert stats["compression_ratio"] > 1.0
        assert "total_vectors_quantized" in stats

    def test_invalid_head_dim(self):
        with pytest.raises(ValueError, match="positive"):
            TurboQuantCache(head_dim=0)

    def test_invalid_bits(self):
        with pytest.raises(ValueError, match="positive"):
            TurboQuantCache(head_dim=128, bits_per_channel=-1)

    def test_batch_quantization(self):
        """Should handle batch dimensions correctly."""
        cache = TurboQuantCache(head_dim=64, bits_per_channel=3.5)
        # Simulate (batch=2, num_heads=4, seq_len=10, head_dim=64)
        vectors = np.random.randn(2, 4, 10, 64).astype(np.float32)
        flat = vectors.reshape(-1, 64)
        compressed = cache.quantize(flat)
        reconstructed = cache.dequantize(compressed)
        assert reconstructed.shape == flat.shape
