"""Integration tests for the backtesting engine."""

import numpy as np
import pytest

from backend.engine.backtester import BacktestParams, run_backtest
from backend.tests.conftest import generate_fbm


def _make_candles(prices: np.ndarray) -> list[dict]:
    """Convert a price array to candle format."""
    candles = []
    for i in range(1, len(prices)):
        candles.append({
            "open_time": i,
            "open": float(prices[i - 1]),
            "high": float(max(prices[i - 1], prices[i]) * 1.001),
            "low": float(min(prices[i - 1], prices[i]) * 0.999),
            "close": float(prices[i]),
            "volume": 100.0,
        })
    return candles


class TestBacktester:
    def test_runs_without_error(self):
        """Backtest should complete on synthetic data."""
        fbm = generate_fbm(2000, H=0.65, seed=42)
        prices = fbm * 50 + 50000
        prices = np.maximum(prices, 100)  # Floor
        candles = _make_candles(prices)

        params = BacktestParams(
            initial_capital=10000,
            price_window=512,  # Smaller window for faster test
        )
        result = run_backtest(candles, params)

        assert result.metrics is not None
        assert len(result.equity_curve) > 0
        assert result.metrics.total_return is not None

    def test_equity_curve_length(self):
        """Equity curve should have one point per candle."""
        fbm = generate_fbm(1500, H=0.6, seed=45)
        prices = fbm * 50 + 50000
        prices = np.maximum(prices, 100)
        candles = _make_candles(prices)

        params = BacktestParams(price_window=256)
        result = run_backtest(candles, params)

        assert len(result.equity_curve) == len(candles)

    def test_initial_capital_preserved_when_no_trades(self):
        """With very short data (< price_window), no trades should happen."""
        prices = np.linspace(50000, 50100, 50)
        candles = _make_candles(prices)

        params = BacktestParams(price_window=1024)
        result = run_backtest(candles, params)

        # Should not have traded (not enough data for Hurst)
        assert result.metrics.total_trades == 0
        assert abs(result.equity_curve[-1]["equity"] - 10000.0) < 0.01

    def test_metrics_fields(self):
        """Verify all metric fields are populated."""
        fbm = generate_fbm(2000, H=0.7, seed=50)
        prices = fbm * 50 + 50000
        prices = np.maximum(prices, 100)
        candles = _make_candles(prices)

        params = BacktestParams(price_window=512)
        result = run_backtest(candles, params)
        m = result.metrics

        assert isinstance(m.total_return, float)
        assert isinstance(m.max_drawdown, float)
        assert isinstance(m.sharpe_ratio, float)
        assert isinstance(m.win_rate, float)
        assert isinstance(m.total_trades, int)
        assert 0.0 <= m.max_drawdown <= 1.0 or m.max_drawdown == 0.0
        assert 0.0 <= m.win_rate <= 1.0 or m.total_trades == 0

    def test_hurst_history_populated(self):
        """Hurst history should have entries after buffer fills."""
        fbm = generate_fbm(1500, H=0.6, seed=51)
        prices = fbm * 50 + 50000
        prices = np.maximum(prices, 100)
        candles = _make_candles(prices)

        params = BacktestParams(price_window=256)
        result = run_backtest(candles, params)

        assert len(result.hurst_history) > 0
        entry = result.hurst_history[0]
        assert "H" in entry
        assert "regime" in entry
        assert "signal" in entry
