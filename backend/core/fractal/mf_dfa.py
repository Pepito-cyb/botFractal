"""
Multifractal Detrended Fluctuation Analysis (MF-DFA).

Based on: Tang et al. (2024) "Stylized Facts of High-Frequency Bitcoin Time Series"
arXiv:2402.11930v2, Eqs. 31-37.

Also references: Kantelhardt et al. (2002) "Multifractal detrended fluctuation
analysis of nonstationary time series" Physica A, 316, 87-114.

Steps:
  1. Cumulative profile: I*(t) = sum(X_k - <X>)           (Eq. 31)
  2. Divide into N_s segments of length s
  3. Detrend each segment (linear fit), compute F^2(v,s)   (Eq. 32)
  4. Compute F_w(s) for moment orders w                    (Eq. 33)
  5. Fit F_w(s) ~ s^{h(w)} for the Hurst spectrum          (Eq. 34)
"""

from dataclasses import dataclass, field

import numpy as np
from scipy.stats import linregress


@dataclass
class HurstSpectrum:
    q: float
    h: float
    r_squared: float
    std_error: float


@dataclass
class MFDFAResult:
    H: float  # h(2) — standard DFA Hurst exponent
    h_spectrum: dict[float, HurstSpectrum] = field(default_factory=dict)
    delta_h: float = 0.0  # multifractal width: max(h) - min(h)
    scales: np.ndarray = field(default_factory=lambda: np.array([]))
    Fq: np.ndarray = field(default_factory=lambda: np.array([]))


def compute_mfdfa(
    prices: np.ndarray,
    q_range: tuple[float, float] = (-5.0, 5.0),
    q_step: float = 0.5,
    s_min: int = 10,
    s_max: int | None = None,
    num_scales: int = 20,
    detrend_order: int = 1,
) -> MFDFAResult:
    """Compute MF-DFA on a price series.

    Args:
        prices: Array of close prices.
        q_range: Range of moment orders (min, max).
        q_step: Step between q values.
        s_min: Minimum segment length.
        s_max: Maximum segment length (default N//4).
        num_scales: Number of logarithmically-spaced scales.
        detrend_order: Polynomial order for detrending (1=linear).

    Returns:
        MFDFAResult with H=h(2), full h(w) spectrum, multifractal width.
    """
    returns = np.diff(prices)
    N = len(returns)

    if N < s_min * 4:
        raise ValueError(f"Need at least {s_min * 4} price points, got {N + 1}")

    mean_return = np.mean(returns)

    # Step 1: Cumulative profile (Eq. 31)
    profile = np.cumsum(returns - mean_return)

    if s_max is None:
        s_max = N // 4
    s_max = min(s_max, N // 2)

    scales = np.unique(
        np.logspace(np.log10(s_min), np.log10(s_max), num_scales).astype(int)
    )
    scales = scales[scales >= s_min]

    q_values = np.arange(q_range[0], q_range[1] + q_step / 2, q_step)
    # Round to avoid floating point issues
    q_values = np.round(q_values, 4)

    Fq = np.zeros((len(q_values), len(scales)))

    for j, s in enumerate(scales):
        s = int(s)
        N_s = N // s
        if N_s < 1:
            continue

        F2 = np.zeros(N_s)
        x_axis = np.arange(s, dtype=np.float64)

        for v in range(N_s):
            segment = profile[v * s : (v + 1) * s]

            # Step 3: Detrend with polynomial fit (Eq. 32)
            coeffs = np.polyfit(x_axis, segment, detrend_order)
            trend = np.polyval(coeffs, x_axis)
            F2[v] = np.mean((segment - trend) ** 2)

        # Filter out zero-variance segments
        F2_pos = F2[F2 > 0]
        if len(F2_pos) < 2:
            continue

        # Step 4: Fluctuation function for each q (Eq. 33)
        for i, q in enumerate(q_values):
            if abs(q) < 1e-10:
                # q → 0: geometric mean
                Fq[i, j] = np.exp(0.5 * np.mean(np.log(F2_pos)))
            else:
                Fq[i, j] = np.mean(F2_pos ** (q / 2.0)) ** (1.0 / q)

    # Step 5: Fit power law F_w(s) ~ s^{h(w)} (Eq. 34)
    h_spectrum: dict[float, HurstSpectrum] = {}
    log_scales = np.log10(scales.astype(float))

    for i, q in enumerate(q_values):
        fq_row = Fq[i, :]
        valid = fq_row > 0
        if np.sum(valid) < 3:
            continue

        slope, _intercept, r_value, _p_value, std_err = linregress(
            log_scales[valid], np.log10(fq_row[valid])
        )
        h_spectrum[float(q)] = HurstSpectrum(
            q=float(q), h=float(slope), r_squared=float(r_value**2), std_error=float(std_err)
        )

    # Primary Hurst = h(2)
    H_primary = h_spectrum[2.0].h if 2.0 in h_spectrum else _fallback_h2(h_spectrum)

    # Multifractal width
    if h_spectrum:
        h_vals = [s.h for s in h_spectrum.values()]
        delta_h = max(h_vals) - min(h_vals)
    else:
        delta_h = 0.0

    return MFDFAResult(
        H=H_primary,
        h_spectrum=h_spectrum,
        delta_h=delta_h,
        scales=scales,
        Fq=Fq,
    )


def _fallback_h2(spectrum: dict[float, HurstSpectrum]) -> float:
    """Find h value closest to q=2 if exact q=2 is missing."""
    if not spectrum:
        return 0.5  # default to random walk
    closest_q = min(spectrum.keys(), key=lambda q: abs(q - 2.0))
    return spectrum[closest_q].h
