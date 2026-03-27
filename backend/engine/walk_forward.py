"""
Walk-Forward (Out-of-Sample) Analysis Engine.

Splits historical data into rolling In-Sample (IS) and Out-of-Sample (OOS)
windows. Optimizes strategy parameters on IS, validates on OOS.
Reports per-window performance and degradation ratio.
"""

from dataclasses import dataclass, field

import numpy as np

from backend.engine.backtester import BacktestParams, BacktestResult, run_backtest


@dataclass
class WalkForwardParams:
    is_window_candles: int = 43200  # 30 days of 1-min data
    oos_window_candles: int = 10080  # 7 days
    step_candles: int = 10080  # Step by OOS window size
    # Parameter grid for optimization
    h_persistent_range: list[float] = field(default_factory=lambda: [0.55, 0.58, 0.60, 0.62, 0.65])
    kelly_cap_range: list[float] = field(default_factory=lambda: [0.3, 0.4, 0.5, 0.6])
    base_params: BacktestParams = field(default_factory=BacktestParams)


@dataclass
class WindowResult:
    window_index: int
    is_start: int
    is_end: int
    oos_start: int
    oos_end: int
    # Best IS params
    best_h_persistent: float
    best_kelly_cap: float
    # Performance
    is_sharpe: float
    oos_sharpe: float
    is_return_pct: float
    oos_return_pct: float
    is_trades: int
    oos_trades: int
    degradation: float  # OOS_sharpe / IS_sharpe (1.0 = no degradation)


@dataclass
class WalkForwardResult:
    windows: list[WindowResult] = field(default_factory=list)
    avg_degradation: float = 0.0
    avg_oos_sharpe: float = 0.0
    avg_oos_return: float = 0.0
    total_oos_trades: int = 0
    oos_equity_curve: list[dict] = field(default_factory=list)


def run_walk_forward(
    candles: list[dict],
    params: WalkForwardParams | None = None,
) -> WalkForwardResult:
    """Run walk-forward analysis.

    Args:
        candles: Full historical candle data, sorted by open_time.
        params: Walk-forward configuration.

    Returns:
        WalkForwardResult with per-window metrics and aggregates.
    """
    if params is None:
        params = WalkForwardParams()

    total_candles = len(candles)
    min_required = params.is_window_candles + params.oos_window_candles
    if total_candles < min_required:
        raise ValueError(
            f"Need at least {min_required} candles, got {total_candles}"
        )

    windows: list[WindowResult] = []
    oos_equity: list[dict] = []
    window_idx = 0
    start = 0

    while start + params.is_window_candles + params.oos_window_candles <= total_candles:
        is_start = start
        is_end = start + params.is_window_candles
        oos_start = is_end
        oos_end = min(oos_start + params.oos_window_candles, total_candles)

        is_candles = candles[is_start:is_end]
        oos_candles = candles[oos_start:oos_end]

        # Optimize on IS window
        best_sharpe = float("-inf")
        best_h = params.base_params.h_persistent
        best_kc = params.base_params.kelly_cap
        best_is_result: BacktestResult | None = None

        for h_p in params.h_persistent_range:
            for kc in params.kelly_cap_range:
                bp = _make_params(params.base_params, h_persistent=h_p, kelly_cap=kc)
                try:
                    result = run_backtest(is_candles, bp)
                    if result.metrics.sharpe_ratio > best_sharpe:
                        best_sharpe = result.metrics.sharpe_ratio
                        best_h = h_p
                        best_kc = kc
                        best_is_result = result
                except Exception:
                    continue

        if best_is_result is None:
            start += params.step_candles
            continue

        # Validate on OOS window with best params
        oos_params = _make_params(params.base_params, h_persistent=best_h, kelly_cap=best_kc)
        try:
            oos_result = run_backtest(oos_candles, oos_params)
        except Exception:
            start += params.step_candles
            continue

        # Compute degradation
        if abs(best_sharpe) > 1e-10:
            degradation = oos_result.metrics.sharpe_ratio / best_sharpe
        else:
            degradation = 0.0

        window = WindowResult(
            window_index=window_idx,
            is_start=is_start,
            is_end=is_end,
            oos_start=oos_start,
            oos_end=oos_end,
            best_h_persistent=best_h,
            best_kelly_cap=best_kc,
            is_sharpe=best_sharpe,
            oos_sharpe=oos_result.metrics.sharpe_ratio,
            is_return_pct=best_is_result.metrics.total_return_pct,
            oos_return_pct=oos_result.metrics.total_return_pct,
            is_trades=best_is_result.metrics.total_trades,
            oos_trades=oos_result.metrics.total_trades,
            degradation=degradation,
        )
        windows.append(window)
        oos_equity.extend(oos_result.equity_curve)

        window_idx += 1
        start += params.step_candles

    # Aggregate
    if windows:
        avg_deg = float(np.mean([w.degradation for w in windows]))
        avg_sharpe = float(np.mean([w.oos_sharpe for w in windows]))
        avg_ret = float(np.mean([w.oos_return_pct for w in windows]))
        total_trades = sum(w.oos_trades for w in windows)
    else:
        avg_deg = avg_sharpe = avg_ret = 0.0
        total_trades = 0

    return WalkForwardResult(
        windows=windows,
        avg_degradation=avg_deg,
        avg_oos_sharpe=avg_sharpe,
        avg_oos_return=avg_ret,
        total_oos_trades=total_trades,
        oos_equity_curve=oos_equity,
    )


def _make_params(base: BacktestParams, **overrides) -> BacktestParams:
    """Create a copy of BacktestParams with specific overrides."""
    d = {
        "initial_capital": base.initial_capital,
        "fee_pct": base.fee_pct,
        "slippage_bps": base.slippage_bps,
        "price_window": base.price_window,
        "h_persistent": base.h_persistent,
        "h_noise_low": base.h_noise_low,
        "h_noise_high": base.h_noise_high,
        "h_anti_persistent": base.h_anti_persistent,
        "kelly_cap": base.kelly_cap,
        "max_position_pct": base.max_position_pct,
        "max_drawdown_pct": base.max_drawdown_pct,
        "sma_fast": base.sma_fast,
        "sma_slow": base.sma_slow,
    }
    d.update(overrides)
    return BacktestParams(**d)
