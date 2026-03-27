"""Tests for q-Gaussian distribution (Tang et al. 2024 Eq. 11)."""

import numpy as np
import pytest

from backend.core.fractal.q_gaussian import (
    fit_q_gaussian,
    q_gaussian_pdf,
    sample_q_gaussian,
)


class TestQGaussianPDF:
    def test_gaussian_limit(self):
        """q→1 should give Gaussian-like PDF."""
        x = np.linspace(-5, 5, 100)
        pdf = q_gaussian_pdf(x, q=1.0, beta=1.0)
        assert np.all(pdf >= 0), "PDF values must be non-negative"
        # Gaussian peak at x=0
        assert pdf[50] > pdf[0]

    def test_heavy_tails(self):
        """q=1.5 should have heavier tails than q=1.01."""
        x = np.array([3.0])
        pdf_heavy = q_gaussian_pdf(x, q=1.5, beta=1.0)
        pdf_light = q_gaussian_pdf(x, q=1.01, beta=1.0)
        assert pdf_heavy > pdf_light, "Higher q should give heavier tails"

    def test_symmetric(self):
        """q-Gaussian should be symmetric around 0."""
        x = np.array([2.0])
        pdf_pos = q_gaussian_pdf(x, q=1.5, beta=1.0)
        pdf_neg = q_gaussian_pdf(-x, q=1.5, beta=1.0)
        np.testing.assert_allclose(pdf_pos, pdf_neg, rtol=1e-10)

    def test_invalid_q(self):
        """q outside (1,3) should raise ValueError."""
        with pytest.raises(ValueError):
            q_gaussian_pdf(np.array([0.0]), q=0.5, beta=1.0)
        with pytest.raises(ValueError):
            q_gaussian_pdf(np.array([0.0]), q=3.5, beta=1.0)

    def test_normalization(self):
        """PDF should integrate to ~1."""
        x = np.linspace(-20, 20, 10000)
        dx = x[1] - x[0]
        pdf = q_gaussian_pdf(x, q=1.5, beta=1.0)
        integral = np.sum(pdf) * dx
        assert abs(integral - 1.0) < 0.05, f"Integral = {integral}, expected ~1.0"


class TestQGaussianSampling:
    def test_sample_shape(self):
        """Should return correct number of samples."""
        samples = sample_q_gaussian(q=1.5, beta=1.0, size=1000)
        assert len(samples) == 1000

    def test_sample_statistics(self):
        """Samples should have zero mean (approximately)."""
        samples = sample_q_gaussian(q=1.5, beta=1.0, size=50000)
        assert abs(np.mean(samples)) < 0.1, f"Mean = {np.mean(samples)}, expected ~0"

    def test_gaussian_limit_sampling(self):
        """q≈1 should give Gaussian-like samples."""
        samples = sample_q_gaussian(q=1.001, beta=1.0, size=10000)
        # Should have kurtosis near 3 (normal)
        from scipy.stats import kurtosis
        k = kurtosis(samples, fisher=False)
        assert 2 < k < 5, f"Kurtosis = {k}, expected near 3 for Gaussian"


class TestQGaussianFit:
    def test_fit_known_q(self):
        """Fitting samples from q=1.5 should recover q ≈ 1.5."""
        samples = sample_q_gaussian(q=1.5, beta=1.0, size=10000)
        fit = fit_q_gaussian(samples)
        assert 1.3 < fit.q < 1.7, f"Expected q ≈ 1.5, got {fit.q}"

    def test_fit_gaussian_data(self):
        """Fitting Gaussian data should give q close to 1."""
        rng = np.random.default_rng(42)
        samples = rng.standard_normal(10000)
        fit = fit_q_gaussian(samples)
        assert fit.q < 1.3, f"Expected q near 1.0 for Gaussian, got {fit.q}"

    def test_fit_few_samples(self):
        """Should raise error with too few samples."""
        with pytest.raises(ValueError, match="at least 30"):
            fit_q_gaussian(np.array([1.0, 2.0, 3.0]))

    def test_fit_output_fields(self):
        """Verify all output fields are populated."""
        samples = sample_q_gaussian(q=1.5, beta=1.0, size=1000)
        fit = fit_q_gaussian(samples)
        assert fit.q > 1.0
        assert fit.beta > 0
        assert fit.nu > 0
        assert fit.n_samples == 1000
