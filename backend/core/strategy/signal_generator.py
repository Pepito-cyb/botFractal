"""
Signal Generator: combines regime detection with trend direction
to produce actionable trading signals.

Logic:
  PERSISTENT + uptrend   → LONG
  PERSISTENT + downtrend → SHORT
  NOISE                  → FLAT (close any open position)
  ANTI_PERSISTENT        → counter-trend or FLAT
  TRANSITION             → FLAT (wait for confirmation)
  Regime change from PERSISTENT to anything → CLOSE
"""

from dataclasses import dataclass
from enum import Enum

import numpy as np

from .regime_detector import Regime, RegimeState


class Action(str, Enum):
    LONG = "LONG"
    SHORT = "SHORT"
    FLAT = "FLAT"
    CLOSE = "CLOSE"


@dataclass
class Signal:
    action: Action
    regime: Regime
    H: float
    trend_direction: int  # +1 uptrend, -1 downtrend, 0 flat
    reason: str


class SignalGenerator:
    """Generates trading signals from regime state and price trend."""

    def __init__(
        self,
        sma_fast: int = 20,
        sma_slow: int = 50,
        enable_anti_persistent_trading: bool = False,
    ):
        self.sma_fast = sma_fast
        self.sma_slow = sma_slow
        self.enable_anti_persistent_trading = enable_anti_persistent_trading
        self._previous_regime: Regime | None = None

    def generate(
        self,
        regime_state: RegimeState,
        prices: np.ndarray,
    ) -> Signal:
        """Generate a trading signal.

        Args:
            regime_state: Current regime from RegimeDetector.
            prices: Recent price array for trend detection.

        Returns:
            Signal with action, regime context, and reasoning.
        """
        regime = regime_state.regime
        H = regime_state.H

        # Detect trend direction via SMA crossover
        trend = self._detect_trend(prices)

        # Check for regime break (was persistent, now isn't)
        regime_broke = (
            self._previous_regime == Regime.PERSISTENT
            and regime != Regime.PERSISTENT
        )
        self._previous_regime = regime

        if regime_broke:
            return Signal(
                action=Action.CLOSE,
                regime=regime,
                H=H,
                trend_direction=trend,
                reason="regime broke from PERSISTENT — fractal memory lost",
            )

        if regime == Regime.PERSISTENT:
            if trend > 0:
                return Signal(
                    action=Action.LONG,
                    regime=regime,
                    H=H,
                    trend_direction=trend,
                    reason=f"PERSISTENT regime (H={H:.3f}) + uptrend",
                )
            elif trend < 0:
                return Signal(
                    action=Action.SHORT,
                    regime=regime,
                    H=H,
                    trend_direction=trend,
                    reason=f"PERSISTENT regime (H={H:.3f}) + downtrend",
                )
            else:
                return Signal(
                    action=Action.FLAT,
                    regime=regime,
                    H=H,
                    trend_direction=trend,
                    reason=f"PERSISTENT regime but no clear trend",
                )

        if regime == Regime.ANTI_PERSISTENT and self.enable_anti_persistent_trading:
            # Mean-reversion: trade against the trend
            if trend > 0:
                return Signal(
                    action=Action.SHORT,
                    regime=regime,
                    H=H,
                    trend_direction=trend,
                    reason=f"ANTI_PERSISTENT (H={H:.3f}) — counter-trend short",
                )
            elif trend < 0:
                return Signal(
                    action=Action.LONG,
                    regime=regime,
                    H=H,
                    trend_direction=trend,
                    reason=f"ANTI_PERSISTENT (H={H:.3f}) — counter-trend long",
                )

        # NOISE, TRANSITION, or ANTI_PERSISTENT without trading enabled
        return Signal(
            action=Action.FLAT,
            regime=regime,
            H=H,
            trend_direction=trend,
            reason=f"regime={regime.value} (H={H:.3f}) — no trade",
        )

    def _detect_trend(self, prices: np.ndarray) -> int:
        """Detect trend direction using SMA crossover.

        Returns +1 (uptrend), -1 (downtrend), or 0 (flat).
        """
        if len(prices) < self.sma_slow:
            return 0

        sma_f = float(np.mean(prices[-self.sma_fast :]))
        sma_s = float(np.mean(prices[-self.sma_slow :]))

        if sma_f > sma_s:
            return 1
        elif sma_f < sma_s:
            return -1
        return 0
