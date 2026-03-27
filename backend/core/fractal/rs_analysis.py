"""
Rescaled Range (R/S) Analysis for Hurst Exponent estimation.

Based on: Edgar E. Peters (1989) "Fractal Structure in the Capital Markets"
Financial Analysts Journal, 45:4, 32-37.

Algorithm (Peters Eqs. 1-6):
  1. X_{t,N} = sum(e_t - M_N)           cumulative deviation
  2. R_N = max(X) - min(X)              range of cumulative deviations
  3. R/S = R_N / S_N                    rescaled range
  4. R/S = (N/2)^H                      Hurst's empirical law (Eq. 3)
  5. H = log(R/S) / log(N) via OLS     regression estimate (Eq. 5)
  6. C_N = 2^(2H-1) - 1                correlation measure (Eq. 6)
"""

from dataclasses import dataclass

import numpy as np
from scipy.stats import linregress


@dataclass
class RSHurstResult:
    H: float
    r_squared: float
    std_error: float
    correlation: float  # C_N = 2^(2H-1) - 1
    n_points: int
    log_n: list[float]
    log_rs: list[float]


def compute_rs_hurst(
    prices: np.ndarray,
    min_segment: int = 6,
    num_scales: int = 20,
) -> RSHurstResult:
    """Compute Hurst exponent via R/S analysis on a price series.

    Args:
        prices: Array of close prices (minimum ~50 points).
        min_segment: Minimum sub-period length (Peters used 6).
        num_scales: Number of logarithmically-spaced segment sizes.

    Returns:
        RSHurstResult with H, fit quality, and correlation.
    """
    if len(prices) < min_segment * 2:
        raise ValueError(f"Need at least {min_segment * 2} prices, got {len(prices)}")

    returns = np.diff(np.log(prices))
    n_total = len(returns)

    n_values = np.unique(
        np.logspace(np.log10(min_segment), np.log10(n_total // 2), num_scales).astype(int)
    )
    n_values = n_values[n_values >= min_segment]

    log_rs_list: list[float] = []
    log_n_list: list[float] = []

    for n in n_values:
        num_segments = n_total // n
        if num_segments < 1:
            continue

        rs_values: list[float] = []
        for seg in range(num_segments):
            segment = returns[seg * n : (seg + 1) * n]
            mean_seg = np.mean(segment)

            # Eq. 1: Cumulative deviation from mean
            deviations = np.cumsum(segment - mean_seg)

            # Eq. 2: Range
            R = float(np.max(deviations) - np.min(deviations))

            # Standard deviation
            S = float(np.std(segment, ddof=1))
            if S > 1e-15:
                rs_values.append(R / S)

        if rs_values:
            log_rs_list.append(float(np.log10(np.mean(rs_values))))
            log_n_list.append(float(np.log10(n)))

    if len(log_rs_list) < 3:
        raise ValueError("Too few valid R/S points for regression")

    # Eq. 5: OLS regression log(R/S) = H * log(N) + c
    slope, _intercept, r_value, _p_value, std_err = linregress(log_n_list, log_rs_list)

    # Eq. 6: Correlation
    correlation = 2 ** (2 * slope - 1) - 1

    return RSHurstResult(
        H=float(slope),
        r_squared=float(r_value**2),
        std_error=float(std_err),
        correlation=float(correlation),
        n_points=len(log_rs_list),
        log_n=log_n_list,
        log_rs=log_rs_list,
    )
