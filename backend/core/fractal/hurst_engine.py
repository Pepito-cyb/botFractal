"""
Unified Hurst Exponent Engine.

Runs both R/S analysis (Peters) and MF-DFA (Tang et al.), using DFA h(2) as
the primary estimator (more robust for non-stationary crypto data) with R/S
as cross-validation.
"""

from dataclasses import dataclass

import numpy as np

from .mf_dfa import MFDFAResult, compute_mfdfa
from .rs_analysis import RSHurstResult, compute_rs_hurst


@dataclass
class HurstResult:
    H: float  # Primary: DFA h(2)
    H_rs: float  # Cross-validation: R/S Hurst
    delta_h: float  # Multifractal width
    r_squared: float  # DFA fit quality for h(2)
    agreement: float  # |H_dfa - H_rs|, lower is better
    dfa_result: MFDFAResult
    rs_result: RSHurstResult


class HurstEngine:
    """Computes Hurst exponent using both R/S and MF-DFA methods."""

    def __init__(
        self,
        dfa_q_range: tuple[float, float] = (-5.0, 5.0),
        dfa_q_step: float = 0.5,
        dfa_min_scale: int = 10,
        dfa_num_scales: int = 20,
        rs_min_segment: int = 6,
        rs_num_scales: int = 20,
    ):
        self.dfa_q_range = dfa_q_range
        self.dfa_q_step = dfa_q_step
        self.dfa_min_scale = dfa_min_scale
        self.dfa_num_scales = dfa_num_scales
        self.rs_min_segment = rs_min_segment
        self.rs_num_scales = rs_num_scales

    def compute(self, prices: np.ndarray) -> HurstResult:
        """Compute Hurst exponent from a price array.

        Args:
            prices: Array of close prices (recommended >= 256 points).

        Returns:
            HurstResult with primary H (DFA), cross-validation H (R/S),
            and multifractal spectrum information.
        """
        dfa_result = compute_mfdfa(
            prices,
            q_range=self.dfa_q_range,
            q_step=self.dfa_q_step,
            s_min=self.dfa_min_scale,
            num_scales=self.dfa_num_scales,
        )

        rs_result = compute_rs_hurst(
            prices,
            min_segment=self.rs_min_segment,
            num_scales=self.rs_num_scales,
        )

        # DFA h(2) is primary — Tang et al. showed R/S is biased for BTC
        r_squared = 0.0
        if 2.0 in dfa_result.h_spectrum:
            r_squared = dfa_result.h_spectrum[2.0].r_squared

        return HurstResult(
            H=dfa_result.H,
            H_rs=rs_result.H,
            delta_h=dfa_result.delta_h,
            r_squared=r_squared,
            agreement=abs(dfa_result.H - rs_result.H),
            dfa_result=dfa_result,
            rs_result=rs_result,
        )

    def compute_fast(self, prices: np.ndarray) -> HurstResult:
        """Fast computation: only h(2) from DFA + R/S, skip full spectrum.

        Use this for the 1-minute tick loop; use compute() for backtest/analysis.
        """
        dfa_result = compute_mfdfa(
            prices,
            q_range=(2.0, 2.0),
            q_step=1.0,
            s_min=self.dfa_min_scale,
            num_scales=self.dfa_num_scales,
        )

        rs_result = compute_rs_hurst(
            prices,
            min_segment=self.rs_min_segment,
            num_scales=self.rs_num_scales,
        )

        r_squared = 0.0
        if 2.0 in dfa_result.h_spectrum:
            r_squared = dfa_result.h_spectrum[2.0].r_squared

        return HurstResult(
            H=dfa_result.H,
            H_rs=rs_result.H,
            delta_h=0.0,  # not computed in fast mode
            r_squared=r_squared,
            agreement=abs(dfa_result.H - rs_result.H),
            dfa_result=dfa_result,
            rs_result=rs_result,
        )
