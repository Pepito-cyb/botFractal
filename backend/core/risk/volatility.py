"""
Volatility tracking and spike detection.

Computes rolling standard deviation of log returns and detects
volatility spikes that should trigger Kelly fraction reduction.
"""

from dataclasses import dataclass

import numpy as np


@dataclass
class VolatilityState:
    current_sigma: float  # Current rolling volatility
    mean_sigma: float  # Long-term average volatility
    sigma_zscore: float  # How many std devs above mean
    is_spike: bool  # True if zscore > spike_threshold


class VolatilityTracker:
    """Tracks rolling volatility and detects spikes."""

    def __init__(
        self,
        short_window: int = 60,
        long_window: int = 1440,  # 1 day of 1-min candles
        spike_threshold: float = 2.0,
    ):
        self.short_window = short_window
        self.long_window = long_window
        self.spike_threshold = spike_threshold

    def compute(self, prices: np.ndarray) -> VolatilityState:
        """Compute volatility state from price array.

        Args:
            prices: Array of close prices.

        Returns:
            VolatilityState with current sigma, mean sigma, and spike flag.
        """
        if len(prices) < 3:
            return VolatilityState(
                current_sigma=0.0, mean_sigma=0.0, sigma_zscore=0.0, is_spike=False
            )

        log_returns = np.diff(np.log(prices))

        # Short-term volatility
        short_data = log_returns[-min(self.short_window, len(log_returns)) :]
        current_sigma = float(np.std(short_data, ddof=1)) if len(short_data) > 1 else 0.0

        # Long-term volatility
        long_data = log_returns[-min(self.long_window, len(log_returns)) :]
        mean_sigma = float(np.std(long_data, ddof=1)) if len(long_data) > 1 else current_sigma

        # Z-score of current vol relative to long-term
        if mean_sigma > 1e-15:
            # Use rolling std of short-window sigmas as the "vol of vol"
            # Simplified: compare directly
            sigma_zscore = (current_sigma - mean_sigma) / mean_sigma
        else:
            sigma_zscore = 0.0

        return VolatilityState(
            current_sigma=current_sigma,
            mean_sigma=mean_sigma,
            sigma_zscore=sigma_zscore,
            is_spike=sigma_zscore > self.spike_threshold,
        )
