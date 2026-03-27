"""Tests for Kelly Criterion (Thorp 2007) with fee adjustments."""

import numpy as np
import pytest

from backend.core.kelly.criterion import (
    KellyResult,
    fractional_kelly,
    growth_rate,
    kelly_continuous,
    kelly_discrete,
)
from backend.core.kelly.position_sizer import PositionSizer


class TestKellyDiscrete:
    def test_thorp_example_1(self):
        """Thorp Example 2.1: p=0.53, even payoff → f*=p-q=0.06 (no fees)."""
        result = kelly_discrete(p=0.53, b=1.0, fee_pct=0.0)
        assert abs(result.f_star - 0.06) < 0.001, f"Expected f*=0.06, got {result.f_star}"
        assert result.edge > 0

    def test_thorp_theorem_1vi(self):
        """Thorp Theorem 1(vi): p=0.51, b=1 → f*=0.02 (no fees)."""
        result = kelly_discrete(p=0.51, b=1.0, fee_pct=0.0)
        assert abs(result.f_star - 0.02) < 0.001, f"Expected f*=0.02, got {result.f_star}"

    def test_uneven_payoff(self):
        """General Kelly: f* = (bp-q)/b (no fees)."""
        result = kelly_discrete(p=0.4, b=3.0, fee_pct=0.0)
        assert abs(result.f_star - 0.2) < 0.001, f"Expected f*=0.2, got {result.f_star}"

    def test_no_edge(self):
        """Zero or negative edge should return f*=0."""
        result = kelly_discrete(p=0.4, b=1.0)
        assert result.f_star == 0.0
        assert result.edge < 0

    def test_positive_growth_rate(self):
        """Positive edge should give positive growth rate."""
        result = kelly_discrete(p=0.55, b=1.0)
        assert result.growth_rate > 0

    def test_extreme_p_clamped(self):
        """p=0 and p=1 should be clamped, not crash."""
        r0 = kelly_discrete(p=0.0, b=1.0)
        assert r0.f_star == 0.0  # No edge at p≈0
        r1 = kelly_discrete(p=1.0, b=1.0)
        assert r1.f_star > 0  # Always wins at p≈1

    def test_extreme_b_clamped(self):
        """b=0 or negative should be clamped, not crash."""
        r = kelly_discrete(p=0.5, b=-1.0)
        assert r.f_star == 0.0  # No edge with tiny b


class TestKellyFees:
    def test_fees_reduce_kelly_fraction(self):
        """With fees, f* should be smaller than without fees."""
        no_fees = kelly_discrete(p=0.55, b=1.0, fee_pct=0.0)
        with_fees = kelly_discrete(p=0.55, b=1.0, fee_pct=0.002)
        assert with_fees.f_star < no_fees.f_star, \
            f"Fees should reduce f*: {with_fees.f_star} vs {no_fees.f_star}"

    def test_high_fees_kill_edge(self):
        """If fees exceed the gross edge, f* should be 0."""
        # p=0.51, b=1 → gross edge = 0.02. Fees of 5% destroy it.
        result = kelly_discrete(p=0.51, b=1.0, fee_pct=0.05)
        assert result.f_star == 0.0, f"High fees should kill edge, got f*={result.f_star}"
        assert result.edge < 0

    def test_fee_drag_reported(self):
        """fee_drag should show how much fees reduce the edge."""
        result = kelly_discrete(p=0.55, b=1.0, fee_pct=0.002)
        assert result.fee_drag > 0
        assert result.edge < result.edge_gross

    def test_moderate_fees_still_allow_trading(self):
        """Normal crypto fees (0.2%) should still allow trading with decent edge."""
        result = kelly_discrete(p=0.55, b=1.2, fee_pct=0.002)
        assert result.f_star > 0, "0.2% fees shouldn't kill a 10%+ edge"
        assert result.edge > 0

    def test_continuous_kelly_with_fees(self):
        """Continuous Kelly should also reduce f* with fees."""
        no_fees = kelly_continuous(m=0.10, s=0.20, fee_pct=0.0)
        with_fees = kelly_continuous(m=0.10, s=0.20, fee_pct=0.002)
        assert with_fees.f_star < no_fees.f_star

    def test_continuous_fees_kill_small_drift(self):
        """If drift is smaller than fees, f* should be 0."""
        result = kelly_continuous(m=0.001, s=0.20, fee_pct=0.002)
        assert result.f_star == 0.0


class TestKellyContinuous:
    def test_basic(self):
        result = kelly_continuous(m=0.10, s=0.20, r=0.0)
        expected = 0.10 / (0.20**2)
        assert abs(result.f_star - expected) < 0.001

    def test_with_risk_free(self):
        result = kelly_continuous(m=0.11, s=0.15, r=0.06)
        expected = (0.11 - 0.06) / (0.15**2)
        assert abs(result.f_star - expected) < 0.01

    def test_zero_volatility(self):
        result = kelly_continuous(m=0.10, s=0.0)
        assert result.f_star == 0.0


class TestFractionalKelly:
    def test_half_kelly(self):
        result = kelly_discrete(p=0.55, b=1.0)
        half = fractional_kelly(result, 0.5)
        assert abs(half - result.f_star / 2) < 1e-10

    def test_full_kelly(self):
        result = kelly_discrete(p=0.55, b=1.0)
        full = fractional_kelly(result, 1.0)
        assert abs(full - result.f_star) < 1e-10

    def test_zero_fraction(self):
        result = kelly_discrete(p=0.55, b=1.0)
        zero = fractional_kelly(result, 0.0)
        assert zero == 0.0


class TestGrowthRate:
    def test_at_optimal(self):
        result = kelly_discrete(p=0.55, b=1.0)
        g = growth_rate(result.f_star, p=0.55, b=1.0)
        assert g > 0

    def test_at_zero(self):
        assert growth_rate(0.0, p=0.55, b=1.0) == 0.0

    def test_overbetting(self):
        g = growth_rate(0.5, p=0.51, b=1.0)
        assert g < 0, "Overbetting should give negative growth"


class TestPositionSizerFees:
    def test_small_account_minimum_trade(self):
        """With 50€, a 5% position = 2.50€ → below Binance min $6."""
        sizer = PositionSizer(
            kelly_cap=0.5,
            fee_pct=0.002,
            min_trade_usd=6.0,
            bootstrap_position_pct=0.05,
        )
        ps = sizer.compute(
            equity_usd=50.0,
            win_prob=0.55,
            win_loss_ratio=1.2,
            mean_return=0.001,
            volatility=0.02,
            trade_count=5,
        )
        assert not ps.is_viable, f"50€ * 5% = $2.50 should be below min. Got: {ps.reason}"
        assert ps.position_usd == 0.0

    def test_100_euro_account(self):
        """With 100€, bootstrap 5% = 5€ → still below $6 min."""
        sizer = PositionSizer(
            kelly_cap=0.5,
            fee_pct=0.002,
            min_trade_usd=6.0,
            bootstrap_position_pct=0.05,
        )
        ps = sizer.compute(
            equity_usd=100.0,
            win_prob=0.55,
            win_loss_ratio=1.2,
            mean_return=0.001,
            volatility=0.02,
            trade_count=5,
        )
        assert not ps.is_viable, f"100€ * 5% = $5 below min $6. Got: {ps.reason}"

    def test_200_euro_account_viable(self):
        """With 200€, bootstrap 5% = 10€ → above min, should be viable."""
        sizer = PositionSizer(
            kelly_cap=0.5,
            fee_pct=0.002,
            min_trade_usd=6.0,
            bootstrap_position_pct=0.05,
        )
        ps = sizer.compute(
            equity_usd=200.0,
            win_prob=0.60,
            win_loss_ratio=1.5,
            mean_return=0.002,
            volatility=0.02,
            trade_count=5,
        )
        assert ps.is_viable, f"200€ * 5% = $10 should be viable. Got: {ps.reason}"
        assert ps.position_usd > 6.0

    def test_1000_account_full_kelly(self):
        """With 1000€ and 50+ trades, should use full fee-adjusted Kelly."""
        sizer = PositionSizer(
            kelly_cap=0.5,
            fee_pct=0.002,
            min_trade_usd=6.0,
        )
        ps = sizer.compute(
            equity_usd=1000.0,
            win_prob=0.55,
            win_loss_ratio=1.3,
            mean_return=0.002,
            volatility=0.02,
            trade_count=50,
        )
        assert ps.is_viable
        assert ps.position_usd > 0
        assert ps.position_usd <= 200.0  # Max 20% of 1000

    def test_fees_eat_edge_no_trade(self):
        """If fees consume the entire edge, don't trade regardless of account size."""
        sizer = PositionSizer(
            kelly_cap=0.5,
            fee_pct=0.05,  # Extreme fees (5% round-trip)
            min_trade_usd=6.0,
        )
        ps = sizer.compute(
            equity_usd=10000.0,
            win_prob=0.51,
            win_loss_ratio=1.01,
            mean_return=0.0005,
            volatility=0.02,
            trade_count=100,
        )
        assert not ps.is_viable, f"Extreme fees should kill edge. Got: {ps.reason}"

    def test_fee_impact_reported(self):
        """fee_impact_pct should show what % of gross edge goes to fees."""
        sizer = PositionSizer(fee_pct=0.002)
        ps = sizer.compute(
            equity_usd=1000.0,
            win_prob=0.55,
            win_loss_ratio=1.3,
            mean_return=0.002,
            volatility=0.02,
            trade_count=50,
        )
        assert 0 <= ps.fee_impact_pct <= 1.0, f"Fee impact should be 0-100%, got {ps.fee_impact_pct}"

    def test_large_account_same_pct_as_small(self):
        """Kelly fraction (%) should be the same regardless of account size
        (only the USD amount changes). Fee % is the same for both."""
        sizer = PositionSizer(fee_pct=0.002, min_trade_usd=6.0)
        params = dict(
            win_prob=0.55, win_loss_ratio=1.3,
            mean_return=0.002, volatility=0.02, trade_count=50,
        )
        small = sizer.compute(equity_usd=500.0, **params)
        large = sizer.compute(equity_usd=50000.0, **params)

        if small.is_viable and large.is_viable:
            assert abs(small.position_pct - large.position_pct) < 0.001, \
                f"Kelly % should be same: {small.position_pct} vs {large.position_pct}"
