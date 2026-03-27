"""
Position Sizer: applies Kelly Criterion with safety constraints.

Wraps the raw Kelly fraction with:
  - Fee-adjusted Kelly (net edge must exceed costs)
  - Half-Kelly cap (Thorp Section 7.3)
  - Volatility-adaptive scaling
  - Maximum position limit
  - Minimum trade size (exchange minimum notional)
  - Minimum edge threshold AFTER fees
  - Bayesian blending for low trade counts

Critical insight from Thorp: overbetting is catastrophic. With small
accounts (100€, 500€), fees eat a larger % of each trade, so the
effective edge is smaller and Kelly naturally recommends smaller positions
or no trade at all. This is correct behavior — if fees > edge, don't trade.
"""

from dataclasses import dataclass

from .criterion import KellyResult, fractional_kelly, kelly_continuous, kelly_discrete


@dataclass
class PositionSize:
    kelly_raw: float  # Raw f* from Kelly formula (fee-adjusted)
    kelly_adjusted: float  # After Half-Kelly + safety caps
    position_pct: float  # Final percentage of equity to deploy
    position_usd: float  # Actual USD amount (0 if below minimum)
    reason: str  # Explanation of adjustment
    fee_impact_pct: float  # How much fees reduce the edge (0-1)
    is_viable: bool  # Whether trade meets all minimums


class PositionSizer:
    """Computes safe position sizes using Kelly Criterion with fee awareness."""

    def __init__(
        self,
        kelly_cap: float = 0.5,  # Half-Kelly
        max_position_pct: float = 0.20,  # Max 20% of equity
        min_edge: float = 0.005,  # Minimum NET edge to trade (after fees)
        min_trades_for_full: int = 30,  # Trades before trusting stats
        bootstrap_position_pct: float = 0.05,  # 5% while learning
        fee_pct: float = 0.002,  # Round-trip fees (0.1% maker + 0.1% taker = 0.2%)
        min_trade_usd: float = 6.0,  # Binance min notional ~5 USDT + margin
        slippage_bps: float = 5.0,  # Expected slippage in basis points
    ):
        self.kelly_cap = kelly_cap
        self.max_position_pct = max_position_pct
        self.min_edge = min_edge
        self.min_trades_for_full = min_trades_for_full
        self.bootstrap_position_pct = bootstrap_position_pct
        self.fee_pct = fee_pct
        self.min_trade_usd = min_trade_usd
        self.slippage_bps = slippage_bps

    @property
    def total_cost_pct(self) -> float:
        """Total round-trip cost: fees + slippage."""
        return self.fee_pct + (self.slippage_bps / 10000) * 2  # *2 for entry+exit

    def compute(
        self,
        equity_usd: float,
        win_prob: float,
        win_loss_ratio: float,
        mean_return: float,
        volatility: float,
        trade_count: int = 0,
    ) -> PositionSize:
        """Compute safe position size accounting for fees and account size.

        The fee_pct is passed directly into the Kelly formula so the edge
        is calculated NET of costs. This means:
        - With 100€ equity and 5% Kelly → 5€ position → 0.2% fees = 0.01€
          But if edge is only 0.3% and fees are 0.2%, net edge = 0.1% → Kelly
          gives a much smaller fraction automatically.
        - With 10000€ equity, same percentages but fees are proportionally
          the same so Kelly gives the same fraction.

        The KEY protection is: if net edge < min_edge, DON'T TRADE.

        Args:
            equity_usd: Current total equity in USD.
            win_prob: Historical win rate (0-1).
            win_loss_ratio: Average win / average loss (gross).
            mean_return: Mean return per period (gross).
            volatility: Standard deviation of returns.
            trade_count: Number of historical trades for confidence.

        Returns:
            PositionSize with fee-adjusted fractions and viability check.
        """
        total_cost = self.total_cost_pct

        # === Compute fee-adjusted Kelly ===
        discrete = kelly_discrete(win_prob, win_loss_ratio, fee_pct=total_cost)
        continuous = kelly_continuous(mean_return, volatility, fee_pct=total_cost)

        kelly_raw = discrete.f_star
        edge_net = discrete.edge
        edge_gross = discrete.edge_gross
        fee_impact = discrete.fee_drag

        # Fee impact as percentage of gross edge
        if abs(edge_gross) > 1e-10:
            fee_impact_pct = fee_impact / edge_gross
        else:
            fee_impact_pct = 1.0  # Fees consume all edge

        # === Gate 1: Net edge must exceed minimum ===
        if edge_net < self.min_edge:
            return PositionSize(
                kelly_raw=kelly_raw,
                kelly_adjusted=0.0,
                position_pct=0.0,
                position_usd=0.0,
                reason=f"net edge {edge_net:.4f} < min {self.min_edge} (fees eat {fee_impact_pct:.0%} of gross edge {edge_gross:.4f})",
                fee_impact_pct=fee_impact_pct,
                is_viable=False,
            )

        # === Apply fractional Kelly cap ===
        kelly_adjusted = fractional_kelly(discrete, self.kelly_cap)

        # === Enforce maximum position ===
        kelly_adjusted = min(kelly_adjusted, self.max_position_pct)

        # === Bootstrap phase: limit while trade statistics are unreliable ===
        if trade_count < self.min_trades_for_full:
            kelly_adjusted = min(kelly_adjusted, self.bootstrap_position_pct)
            reason = f"bootstrap ({trade_count}/{self.min_trades_for_full} trades)"
        else:
            reason = f"kelly={discrete.f_star:.4f} * {self.kelly_cap} cap"

        # === Compute actual USD amount ===
        position_usd = equity_usd * kelly_adjusted

        # === Gate 2: Minimum trade size (exchange minimum notional) ===
        if position_usd < self.min_trade_usd:
            return PositionSize(
                kelly_raw=kelly_raw,
                kelly_adjusted=kelly_adjusted,
                position_pct=kelly_adjusted,
                position_usd=0.0,
                reason=f"position ${position_usd:.2f} < exchange minimum ${self.min_trade_usd:.2f} (equity=${equity_usd:.2f})",
                fee_impact_pct=fee_impact_pct,
                is_viable=False,
            )

        # === Gate 3: Verify trade is profitable after all costs ===
        # Expected profit = position * net_edge_per_trade
        # Must be > 0 (already guaranteed by Gate 1, but double-check with actual USD)
        expected_profit_usd = position_usd * edge_net
        total_fees_usd = position_usd * total_cost
        if expected_profit_usd <= total_fees_usd * 0.5:
            # Expected profit less than half of fees — not worth the risk
            return PositionSize(
                kelly_raw=kelly_raw,
                kelly_adjusted=0.0,
                position_pct=0.0,
                position_usd=0.0,
                reason=f"expected profit ${expected_profit_usd:.4f} too close to fees ${total_fees_usd:.4f}",
                fee_impact_pct=fee_impact_pct,
                is_viable=False,
            )

        return PositionSize(
            kelly_raw=kelly_raw,
            kelly_adjusted=kelly_adjusted,
            position_pct=kelly_adjusted,
            position_usd=position_usd,
            reason=reason + f" | fees={fee_impact_pct:.0%} of edge | size=${position_usd:.2f}",
            fee_impact_pct=fee_impact_pct,
            is_viable=True,
        )
