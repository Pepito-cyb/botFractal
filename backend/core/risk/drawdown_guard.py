"""
Drawdown Guard: circuit breaker for max drawdown protection.

Tracks peak equity and current drawdown. Triggers when drawdown
exceeds configurable threshold (default 15%).
"""

from dataclasses import dataclass


@dataclass
class DrawdownState:
    peak_equity: float
    current_equity: float
    drawdown_pct: float
    is_breached: bool


class DrawdownGuard:
    """Monitors equity drawdown and triggers circuit breaker."""

    def __init__(self, max_drawdown_pct: float = 0.15):
        self.max_drawdown_pct = max_drawdown_pct
        self._peak_equity = 0.0

    def update(self, current_equity: float) -> DrawdownState:
        """Update with current equity and check for breach.

        Args:
            current_equity: Current total equity (balance + unrealized PnL).

        Returns:
            DrawdownState with drawdown percentage and breach flag.
        """
        if current_equity > self._peak_equity:
            self._peak_equity = current_equity

        if self._peak_equity > 0:
            drawdown_pct = (self._peak_equity - current_equity) / self._peak_equity
        else:
            drawdown_pct = 0.0

        return DrawdownState(
            peak_equity=self._peak_equity,
            current_equity=current_equity,
            drawdown_pct=drawdown_pct,
            is_breached=drawdown_pct >= self.max_drawdown_pct,
        )

    def reset(self, initial_equity: float) -> None:
        """Reset peak equity tracker."""
        self._peak_equity = initial_equity
