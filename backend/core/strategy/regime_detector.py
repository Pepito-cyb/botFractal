"""
Regime Detector: maps Hurst exponent to market regime.

Based on Peters (1989) interpretation of Hurst exponent:
  H > 0.5  → persistent (trend-following behavior)
  H = 0.5  → random walk (no exploitable pattern)
  H < 0.5  → anti-persistent (mean-reverting behavior)

Thresholds from the user's specification:
  H > 0.60          → PERSISTENT  (confirmed trend, proceed to trade)
  0.45 < H < 0.55   → NOISE      (random, stay in USDT)
  H < 0.40          → ANTI_PERSISTENT (prepare for reversal/short)

Includes hysteresis and debounce to prevent regime flapping.
"""

from dataclasses import dataclass
from enum import Enum


class Regime(str, Enum):
    PERSISTENT = "PERSISTENT"
    NOISE = "NOISE"
    ANTI_PERSISTENT = "ANTI_PERSISTENT"
    TRANSITION = "TRANSITION"  # Between zones, waiting for confirmation


@dataclass
class RegimeState:
    regime: Regime
    H: float
    confidence_ticks: int  # How many consecutive ticks in this regime
    previous_regime: Regime


class RegimeDetector:
    """Detects market regime from Hurst exponent with hysteresis."""

    def __init__(
        self,
        h_persistent: float = 0.60,
        h_noise_low: float = 0.45,
        h_noise_high: float = 0.55,
        h_anti_persistent: float = 0.40,
        hysteresis: float = 0.02,
        debounce_ticks: int = 3,
        ema_alpha: float = 0.3,
    ):
        self.h_persistent = h_persistent
        self.h_noise_low = h_noise_low
        self.h_noise_high = h_noise_high
        self.h_anti_persistent = h_anti_persistent
        self.hysteresis = hysteresis
        self.debounce_ticks = debounce_ticks
        self.ema_alpha = ema_alpha

        self._current_regime = Regime.NOISE
        self._pending_regime: Regime | None = None
        self._pending_count = 0
        self._h_ema: float | None = None

    def update(self, raw_H: float) -> RegimeState:
        """Update regime based on new Hurst exponent value.

        Applies EMA smoothing, then classifies with hysteresis and
        requires debounce_ticks consecutive readings in a new regime
        before switching.

        Args:
            raw_H: Raw Hurst exponent from fractal analysis.

        Returns:
            RegimeState with current regime and confidence.
        """
        # EMA smoothing
        if self._h_ema is None:
            self._h_ema = raw_H
        else:
            self._h_ema = self.ema_alpha * raw_H + (1 - self.ema_alpha) * self._h_ema

        H = self._h_ema

        # Classify with hysteresis
        new_regime = self._classify(H)

        previous = self._current_regime

        if new_regime == self._current_regime:
            self._pending_regime = None
            self._pending_count = 0
        elif new_regime == self._pending_regime:
            self._pending_count += 1
            if self._pending_count >= self.debounce_ticks:
                self._current_regime = new_regime
                self._pending_regime = None
                self._pending_count = 0
        else:
            self._pending_regime = new_regime
            self._pending_count = 1

        return RegimeState(
            regime=self._current_regime,
            H=H,
            confidence_ticks=self._pending_count if self._pending_regime else self.debounce_ticks,
            previous_regime=previous,
        )

    def _classify(self, H: float) -> Regime:
        """Classify H into regime with hysteresis bands."""
        current = self._current_regime

        if current == Regime.PERSISTENT:
            if H < self.h_persistent - self.hysteresis:
                if H > self.h_noise_high:
                    return Regime.TRANSITION
                elif H > self.h_noise_low:
                    return Regime.NOISE
                elif H < self.h_anti_persistent:
                    return Regime.ANTI_PERSISTENT
                return Regime.TRANSITION
            return Regime.PERSISTENT

        if current == Regime.ANTI_PERSISTENT:
            if H > self.h_anti_persistent + self.hysteresis:
                if H < self.h_noise_low:
                    return Regime.TRANSITION
                elif H < self.h_noise_high:
                    return Regime.NOISE
                elif H > self.h_persistent:
                    return Regime.PERSISTENT
                return Regime.TRANSITION
            return Regime.ANTI_PERSISTENT

        # NOISE or TRANSITION — classify from scratch
        if H >= self.h_persistent:
            return Regime.PERSISTENT
        elif H <= self.h_anti_persistent:
            return Regime.ANTI_PERSISTENT
        elif self.h_noise_low <= H <= self.h_noise_high:
            return Regime.NOISE
        else:
            return Regime.TRANSITION

    def reset(self) -> None:
        """Reset detector state."""
        self._current_regime = Regime.NOISE
        self._pending_regime = None
        self._pending_count = 0
        self._h_ema = None

    @property
    def current_regime(self) -> Regime:
        return self._current_regime
