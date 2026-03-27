"""
Kelly Criterion for optimal position sizing.

Based on: Edward O. Thorp (2007) "The Kelly Criterion in Blackjack,
Sports Betting, and the Stock Market"

Key formulas:
  - Discrete (uneven payoffs): f* = (bp - q) / b        (Section 2, p.7)
  - Continuous approximation:  f* = (m - r) / s^2        (Eq. 7.3, p.23)
  - Growth rate: g(f) = p*log(1+bf) + q*log(1-f)         (Section 2)
  - Half-Kelly:  f_actual = f* / 2                        (Section 7.3)

Fee-adjusted Kelly:
  Trading costs reduce the effective edge. For a round-trip fee c (entry + exit),
  the net payoffs become:
    win:  b_net = b - c  (you win b but pay c in fees)
    loss: 1 + c          (you lose 1 AND pay c in fees)
  So the fee-adjusted Kelly is: f* = (b_net * p - q) / b_net
  with the additional constraint that b_net * p - q > 0 (net edge must be positive).
"""

from dataclasses import dataclass

import numpy as np


@dataclass
class KellyResult:
    f_star: float  # Optimal fraction
    edge: float  # Expected edge AFTER fees (bp_net - q or m_net - r)
    edge_gross: float  # Expected edge BEFORE fees
    growth_rate: float  # g(f*) = expected log growth per trial
    method: str  # "discrete" or "continuous"
    fee_drag: float  # Total fee cost as fraction of edge


def kelly_discrete(p: float, b: float, fee_pct: float = 0.0) -> KellyResult:
    """Compute Kelly fraction for discrete bets with uneven payoffs.

    From Thorp Section 2 (p.7):
      f* = (bp - q) / b
      g(f) = p * log(1 + b*f) + q * log(1 - f)

    Fee adjustment: round-trip cost c reduces effective win ratio.
      b_net = b - c (wins are smaller)
      Effective loss = 1 + c (losses are larger because you also pay fees)

    Args:
        p: Probability of winning (0 < p < 1).
        b: Win/loss ratio (amount won per unit risked on a win), GROSS.
        fee_pct: Round-trip fee as fraction (e.g., 0.002 = 0.2% total).

    Returns:
        KellyResult with optimal fraction and growth rate, fee-adjusted.
    """
    # Clamp to valid range instead of crashing
    p = max(0.01, min(0.99, p))
    b = max(0.01, b)

    q = 1.0 - p
    edge_gross = b * p - q

    # Fee-adjusted payoffs
    # When you win, you get b but paid fees: net win = b - fee
    # When you lose, you lose 1 and paid fees: net loss = 1 + fee
    # The Kelly formula with asymmetric payoffs (Thorp p.7):
    #   f* = (b_net * p - q_net) / b_net
    # where q_net accounts for the extra loss from fees
    b_net = b - fee_pct
    loss_net = 1.0 + fee_pct

    # Net edge: expected value per unit bet after fees
    # E[return] = p * b_net - q * loss_net
    edge_net = p * b_net - q * loss_net
    fee_drag = edge_gross - edge_net

    if edge_net <= 0 or b_net <= 0:
        return KellyResult(
            f_star=0.0, edge=edge_net, edge_gross=edge_gross,
            growth_rate=0.0, method="discrete", fee_drag=fee_drag,
        )

    # Generalized Kelly for asymmetric payoffs:
    # f* = (p * b_net - q * loss_net) / (b_net * loss_net)
    f_star = edge_net / (b_net * loss_net)

    # Growth rate at optimal fraction (with fees in payoffs)
    g = p * np.log(1 + b_net * f_star) + q * np.log(1 - loss_net * f_star)

    return KellyResult(
        f_star=max(0.0, f_star), edge=edge_net, edge_gross=edge_gross,
        growth_rate=float(g), method="discrete", fee_drag=fee_drag,
    )


def kelly_continuous(m: float, s: float, r: float = 0.0, fee_pct: float = 0.0) -> KellyResult:
    """Compute Kelly fraction using continuous approximation.

    From Thorp Eq. 7.2-7.3 (p.23):
      f* = (m - r) / s^2
      g_inf(f) = r + f*(m-r) - s^2 * f^2 / 2

    Fee adjustment: fees reduce the drift by the round-trip cost per trade.
      m_net = m - fee_pct

    Args:
        m: Expected return (drift rate), GROSS.
        s: Volatility (standard deviation of returns).
        r: Risk-free rate (default 0).
        fee_pct: Round-trip fee as fraction (e.g., 0.002 = 0.2%).

    Returns:
        KellyResult with optimal fraction and growth rate.
    """
    if s <= 1e-15:
        return KellyResult(
            f_star=0.0, edge=0.0, edge_gross=0.0,
            growth_rate=r, method="continuous", fee_drag=0.0,
        )

    edge_gross = m - r
    m_net = m - fee_pct  # Drift reduced by trading costs
    edge_net = m_net - r
    fee_drag = fee_pct

    if edge_net <= 0:
        return KellyResult(
            f_star=0.0, edge=edge_net, edge_gross=edge_gross,
            growth_rate=r, method="continuous", fee_drag=fee_drag,
        )

    f_star = edge_net / (s**2)

    # Growth rate at optimal fraction
    g = r + f_star * edge_net - (s**2) * (f_star**2) / 2

    return KellyResult(
        f_star=f_star, edge=edge_net, edge_gross=edge_gross,
        growth_rate=float(g), method="continuous", fee_drag=fee_drag,
    )


def growth_rate(f: float, p: float, b: float) -> float:
    """Compute growth rate g(f) for a given fraction f (discrete case).

    g(f) = p * log(1 + b*f) + q * log(1 - f)
    """
    if f <= 0:
        return 0.0
    if f >= 1:
        return float("-inf")

    q = 1.0 - p
    return float(p * np.log(1 + b * f) + q * np.log(1 - f))


def fractional_kelly(kelly_result: KellyResult, fraction: float = 0.5) -> float:
    """Apply fractional Kelly (Thorp Section 7.3, p.27-28).

    Half-Kelly (fraction=0.5) is strongly recommended by Thorp:
    - Reduces growth rate by ~25%
    - Dramatically reduces probability of severe drawdowns
    - P(ever halving capital) drops from 1/2 to 1/8

    Args:
        kelly_result: Full Kelly computation result.
        fraction: Fraction of f* to use (default 0.5 = Half-Kelly).

    Returns:
        Adjusted position fraction.
    """
    return max(0.0, kelly_result.f_star * fraction)
