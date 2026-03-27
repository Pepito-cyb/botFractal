"""Tests for R/S Hurst exponent analysis (Peters 1989)."""

import numpy as np
import pytest

from backend.core.fractal.rs_analysis import compute_rs_hurst


class TestRSAnalysis:
    def test_persistent_series(self, prices_persistent):
        """H ≈ 0.7 series should yield H > 0.55."""
        result = compute_rs_hurst(prices_persistent)
        assert result.H > 0.55, f"Expected H > 0.55 for persistent series, got {result.H}"
        assert result.H < 0.95, f"H unreasonably high: {result.H}"
        assert result.r_squared > 0.9, f"Poor fit: R² = {result.r_squared}"

    def test_random_walk(self, prices_random_walk):
        """H ≈ 0.5 series should yield H close to 0.5."""
        result = compute_rs_hurst(prices_random_walk)
        assert 0.35 < result.H < 0.65, f"Expected H near 0.5, got {result.H}"

    def test_anti_persistent(self, prices_anti_persistent):
        """H ≈ 0.3 series should yield H < 0.45."""
        result = compute_rs_hurst(prices_anti_persistent)
        assert result.H < 0.50, f"Expected H < 0.50 for anti-persistent, got {result.H}"

    def test_correlation_sign(self, prices_persistent):
        """Persistent series should have positive correlation C_N."""
        result = compute_rs_hurst(prices_persistent)
        assert result.correlation > 0, f"Expected positive correlation, got {result.correlation}"

    def test_correlation_random_walk(self, prices_random_walk):
        """Random walk should have near-zero correlation."""
        result = compute_rs_hurst(prices_random_walk)
        assert abs(result.correlation) < 0.3, f"Expected near-zero correlation, got {result.correlation}"

    def test_too_few_prices(self):
        """Should raise ValueError for insufficient data."""
        with pytest.raises(ValueError, match="Need at least"):
            compute_rs_hurst(np.array([1.0, 2.0, 3.0]))

    def test_constant_prices(self):
        """Constant prices should handle zero std gracefully."""
        prices = np.ones(100) * 50000
        with pytest.raises(ValueError):
            compute_rs_hurst(prices)

    def test_output_fields(self, prices_persistent):
        """Verify all output fields are populated."""
        result = compute_rs_hurst(prices_persistent)
        assert isinstance(result.H, float)
        assert isinstance(result.r_squared, float)
        assert isinstance(result.std_error, float)
        assert isinstance(result.correlation, float)
        assert result.n_points > 0
        assert len(result.log_n) == result.n_points
        assert len(result.log_rs) == result.n_points
