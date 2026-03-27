"""
q-Gaussian Distribution fitting and sampling.

Based on: Tang et al. (2024) "Stylized Facts of High-Frequency Bitcoin Time Series"
arXiv:2402.11930v2, Eqs. 10-12.

The q-Gaussian PDF (Eq. 11):
    g_q(x) = (1/C_q) * [1 - (1-q)*x^2]^{1/(1-q)}

Normalization constant (Eq. 12):
    C_q = sqrt(pi/(q-1)) * Gamma((3-q)/(2(q-1))) / Gamma(1/(q-1))

Key relationship: q-Gaussian with parameter q is equivalent to a
Student-t distribution with nu = (3-q)/(q-1) degrees of freedom.
This is used for efficient sampling and MLE fitting.
"""

from dataclasses import dataclass

import numpy as np
from scipy import optimize, stats
from scipy.special import gamma as gamma_fn


@dataclass
class QGaussianFit:
    q: float
    beta: float  # scale parameter
    nu: float  # equivalent Student-t degrees of freedom
    log_likelihood: float
    n_samples: int


def q_gaussian_pdf(x: np.ndarray, q: float, beta: float) -> np.ndarray:
    """Compute q-Gaussian PDF values.

    Args:
        x: Points to evaluate.
        q: q parameter (1 < q < 3 for heavy tails; q=1 is Gaussian).
        beta: Scale parameter.

    Returns:
        PDF values at each x.
    """
    if abs(q - 1.0) < 1e-10:
        # Gaussian limit
        return (beta / np.sqrt(2 * np.pi)) * np.exp(-0.5 * (beta * x) ** 2)

    if q <= 1.0 or q >= 3.0:
        raise ValueError(f"q must be in (1, 3), got {q}")

    C_q = _normalization_constant(q)
    bx = beta * x
    arg = 1.0 - (1.0 - q) * bx**2
    arg = np.maximum(arg, 0.0)
    pdf = (beta / C_q) * arg ** (1.0 / (1.0 - q))
    return pdf


def _normalization_constant(q: float) -> float:
    """Compute C_q normalization (Eq. 12)."""
    return float(
        np.sqrt(np.pi / (q - 1))
        * gamma_fn((3 - q) / (2 * (q - 1)))
        / gamma_fn(1.0 / (q - 1))
    )


def fit_q_gaussian(returns: np.ndarray) -> QGaussianFit:
    """Fit q-Gaussian distribution to return data via Student-t MLE.

    Uses the equivalence: q-Gaussian(q, beta) ~ Student-t(nu)
    where nu = (3-q)/(q-1).

    Args:
        returns: Array of price returns (log or simple).

    Returns:
        QGaussianFit with estimated q, beta, and fit quality.
    """
    returns = returns[np.isfinite(returns)]
    if len(returns) < 30:
        raise ValueError(f"Need at least 30 returns for fitting, got {len(returns)}")

    # Standardize for numerical stability
    std = np.std(returns)
    if std < 1e-15:
        raise ValueError("Returns have zero variance")
    standardized = returns / std

    # Fit Student-t distribution (nu, loc, scale) via MLE
    nu_fit, loc_fit, scale_fit = stats.t.fit(standardized)

    # Clamp nu to valid range for q-Gaussian (nu > 0 means q < 3)
    nu_fit = max(nu_fit, 0.1)

    # Convert Student-t nu to q-Gaussian q
    # nu = (3-q)/(q-1) => q = (nu+3)/(nu+1)
    q = (nu_fit + 3) / (nu_fit + 1)
    q = min(max(q, 1.01), 2.99)  # keep in valid range

    # Recover beta from scale
    # Student-t scale = 1/(beta * sqrt(nu))
    beta = 1.0 / (scale_fit * np.sqrt(nu_fit) * std)

    # Compute log-likelihood
    ll = float(np.sum(stats.t.logpdf(standardized, df=nu_fit, loc=loc_fit, scale=scale_fit)))

    return QGaussianFit(
        q=q,
        beta=beta,
        nu=nu_fit,
        log_likelihood=ll,
        n_samples=len(returns),
    )


def sample_q_gaussian(q: float, beta: float, size: int) -> np.ndarray:
    """Generate random samples from q-Gaussian distribution.

    Uses Student-t equivalence for efficient sampling:
    q-Gaussian(q, beta) ~ Student-t(nu) with nu=(3-q)/(q-1),
    scaled by 1/(beta * sqrt(nu)).

    Args:
        q: q parameter (1 < q < 3).
        beta: Scale parameter.
        size: Number of samples.

    Returns:
        Array of random samples.
    """
    if abs(q - 1.0) < 1e-10:
        return np.random.normal(0, 1.0 / beta, size=size)

    nu = (3.0 - q) / (q - 1.0)
    scale = 1.0 / (beta * np.sqrt(nu))
    return stats.t.rvs(df=nu, scale=scale, size=size)
