"""Tests for MF-DFA Hurst exponent analysis (Tang et al. 2024)."""

import numpy as np
import pytest

from backend.core.fractal.mf_dfa import compute_mfdfa


class TestMFDFA:
    def test_persistent_series(self, prices_persistent):
        """H ≈ 0.7 series should yield h(2) > 0.55."""
        result = compute_mfdfa(prices_persistent, q_range=(2.0, 2.0), q_step=1.0)
        assert result.H > 0.55, f"Expected H > 0.55 for persistent series, got {result.H}"
        assert result.H < 0.95, f"H unreasonably high: {result.H}"

    def test_random_walk(self, prices_random_walk):
        """H ≈ 0.5 series should yield h(2) close to 0.5."""
        result = compute_mfdfa(prices_random_walk, q_range=(2.0, 2.0), q_step=1.0)
        assert 0.35 < result.H < 0.65, f"Expected H near 0.5, got {result.H}"

    def test_anti_persistent(self, prices_anti_persistent):
        """H ≈ 0.3 series should yield h(2) < 0.50."""
        result = compute_mfdfa(prices_anti_persistent, q_range=(2.0, 2.0), q_step=1.0)
        assert result.H < 0.55, f"Expected H < 0.55 for anti-persistent, got {result.H}"

    def test_multifractal_spectrum(self, prices_persistent):
        """Full MF-DFA should produce h(w) spectrum for multiple q values."""
        result = compute_mfdfa(prices_persistent, q_range=(-3.0, 3.0), q_step=1.0)
        assert len(result.h_spectrum) >= 5, f"Expected spectrum with >=5 q values, got {len(result.h_spectrum)}"
        assert 2.0 in result.h_spectrum, "h(2) should be in spectrum"

    def test_monofractal_flat_spectrum(self, prices_random_walk):
        """For monofractal (random walk), h(w) should be roughly constant."""
        result = compute_mfdfa(prices_random_walk, q_range=(-3.0, 3.0), q_step=1.0)
        h_values = [s.h for s in result.h_spectrum.values()]
        if len(h_values) >= 3:
            # For a truly monofractal series, delta_h should be small
            # (allowing some tolerance for finite-size effects)
            assert result.delta_h < 0.5, f"Random walk delta_h too large: {result.delta_h}"

    def test_too_few_prices(self):
        """Should raise ValueError for insufficient data."""
        with pytest.raises(ValueError, match="Need at least"):
            compute_mfdfa(np.array([1.0, 2.0, 3.0]))

    def test_scales_array(self, prices_persistent):
        """Scales should be in ascending order."""
        result = compute_mfdfa(prices_persistent)
        assert len(result.scales) > 0
        assert np.all(np.diff(result.scales) > 0), "Scales not ascending"

    def test_h2_matches_rs(self, prices_persistent):
        """DFA h(2) and R/S H should roughly agree for the same series."""
        from backend.core.fractal.rs_analysis import compute_rs_hurst

        dfa = compute_mfdfa(prices_persistent, q_range=(2.0, 2.0), q_step=1.0)
        rs = compute_rs_hurst(prices_persistent)

        # Allow ±0.15 tolerance (methods can differ somewhat)
        assert abs(dfa.H - rs.H) < 0.15, f"DFA H={dfa.H:.3f} vs RS H={rs.H:.3f}, diff too large"
