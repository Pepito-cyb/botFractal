"""Shared test fixtures: synthetic price series with known Hurst exponents."""

import numpy as np
import pytest


def generate_fbm(n: int, H: float, seed: int = 42) -> np.ndarray:
    """Generate approximate fractional Brownian motion (fBm) using
    the Cholesky method on the covariance matrix.

    Args:
        n: Number of increments.
        H: Hurst exponent (0 < H < 1).
        seed: Random seed for reproducibility.

    Returns:
        Array of cumulative fBm values (length n+1), suitable as "prices"
        when shifted to positive range.
    """
    rng = np.random.default_rng(seed)

    # Build covariance matrix for fGn (fractional Gaussian noise)
    cov_row = np.zeros(n)
    for k in range(n):
        cov_row[k] = 0.5 * (abs(k + 1) ** (2 * H) - 2 * abs(k) ** (2 * H) + abs(k - 1) ** (2 * H))

    # Build symmetric Toeplitz covariance matrix
    from scipy.linalg import toeplitz
    cov_matrix = toeplitz(cov_row)

    # Cholesky decomposition
    L = np.linalg.cholesky(cov_matrix)

    # Generate fGn
    z = rng.standard_normal(n)
    fgn = L @ z

    # Cumulative sum to get fBm
    fbm = np.concatenate([[0], np.cumsum(fgn)])

    return fbm


@pytest.fixture
def prices_persistent():
    """Synthetic prices with H ~ 0.7 (persistent/trending)."""
    fbm = generate_fbm(1024, H=0.7, seed=42)
    prices = fbm * 100 + 50000
    return prices


@pytest.fixture
def prices_random_walk():
    """Synthetic prices with H ~ 0.5 (random walk)."""
    fbm = generate_fbm(1024, H=0.5, seed=43)
    prices = fbm * 100 + 50000
    return prices


@pytest.fixture
def prices_anti_persistent():
    """Synthetic prices with H ~ 0.3 (anti-persistent/mean-reverting)."""
    fbm = generate_fbm(1024, H=0.3, seed=44)
    prices = fbm * 100 + 50000
    return prices
