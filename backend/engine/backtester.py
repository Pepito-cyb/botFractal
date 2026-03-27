"""
Event-driven Backtesting Engine.

Replays historical kline data through the same strategy pipeline used in
live trading: HurstEngine → RegimeDetector → SignalGenerator → PositionSizer → TradeManager.

Supports configurable fees, slippage, and comprehensive metrics.
"""

from dataclasses import dataclass, field
from datetime import datetime, timezone

import numpy as np

from backend.core.fractal.hurst_engine import HurstEngine
from backend.core.kelly.position_sizer import PositionSizer
from backend.core.risk.drawdown_guard import DrawdownGuard
from backend.core.risk.volatility import VolatilityTracker
from backend.core.strategy.regime_detector import Regime, RegimeDetector
from backend.core.strategy.signal_generator import Action, SignalGenerator
from backend.core.strategy.trade_manager import Side, TradeManager, TradeRecord
from backend.data.price_buffer import PriceBuffer


@dataclass
class BacktestParams:
    """Configurable backtest parameters."""
    initial_capital: float = 10000.0
    fee_pct: float = 0.001  # 0.1% per trade
    slippage_bps: float = 5.0  # 5 basis points
    price_window: int = 512  # Reduced from 1024 for faster backtest
    hurst_interval: int = 60  # Recalculate Hurst every N candles (1h for 1m data)
    h_persistent: float = 0.60
    h_noise_low: float = 0.45
    h_noise_high: float = 0.55
    h_anti_persistent: float = 0.40
    kelly_cap: float = 0.5
    max_position_pct: float = 0.20
    max_drawdown_pct: float = 0.15
    sma_fast: int = 20
    sma_slow: int = 50


@dataclass
class BacktestMetrics:
    total_return: float = 0.0
    total_return_pct: float = 0.0
    max_drawdown: float = 0.0
    sharpe_ratio: float = 0.0
    sortino_ratio: float = 0.0
    calmar_ratio: float = 0.0
    win_rate: float = 0.0
    profit_factor: float = 0.0
    total_trades: int = 0
    avg_trade_pnl: float = 0.0
    annualized_return: float = 0.0


@dataclass
class BacktestResult:
    params: BacktestParams
    metrics: BacktestMetrics
    equity_curve: list[dict] = field(default_factory=list)
    trades: list[TradeRecord] = field(default_factory=list)
    hurst_history: list[dict] = field(default_factory=list)


def run_backtest(
    candles: list[dict],
    params: BacktestParams | None = None,
) -> BacktestResult:
    """Run a backtest on historical candle data.

    Args:
        candles: List of dicts with keys: open_time, open, high, low, close, volume.
                 Must be sorted by open_time ascending.
        params: Backtest configuration. Uses defaults if None.

    Returns:
        BacktestResult with equity curve, trades, and metrics.
    """
    if params is None:
        params = BacktestParams()

    # Initialize strategy components (SAME classes as live trading)
    hurst_engine = HurstEngine(
        dfa_q_range=(2.0, 2.0),  # Fast mode: only h(2)
        dfa_q_step=1.0,
        dfa_min_scale=10,
        dfa_num_scales=10,  # Reduced for backtest speed
        rs_num_scales=10,
    )
    regime_detector = RegimeDetector(
        h_persistent=params.h_persistent,
        h_noise_low=params.h_noise_low,
        h_noise_high=params.h_noise_high,
        h_anti_persistent=params.h_anti_persistent,
    )
    signal_generator = SignalGenerator(
        sma_fast=params.sma_fast,
        sma_slow=params.sma_slow,
    )
    position_sizer = PositionSizer(
        kelly_cap=params.kelly_cap,
        max_position_pct=params.max_position_pct,
        fee_pct=params.fee_pct * 2,  # Round-trip: entry + exit
        slippage_bps=params.slippage_bps,
        min_trade_usd=6.0,  # Binance minimum notional
    )
    trade_manager = TradeManager()
    vol_tracker = VolatilityTracker()
    drawdown_guard = DrawdownGuard(max_drawdown_pct=params.max_drawdown_pct)
    price_buffer = PriceBuffer(capacity=params.price_window)

    equity = params.initial_capital
    drawdown_guard.reset(equity)

    equity_curve: list[dict] = []
    hurst_history: list[dict] = []
    peak_equity = equity
    candle_count = 0

    # Cache last Hurst/regime/signal between recalculations
    last_hurst_result = None
    last_regime_state = None
    last_signal = None
    last_vol_state = None

    for candle in candles:
        close = candle["close"]
        price_buffer.push(close)
        candle_count += 1
        prices = price_buffer.as_array()

        # Need minimum prices for analysis
        if len(prices) < max(params.price_window // 2, 100):
            equity_curve.append({"time": candle["open_time"], "equity": equity})
            continue

        # Check SL/TP on every candle (must be responsive)
        sl_tp_reason = trade_manager.check_stop_loss_take_profit(close)
        if sl_tp_reason:
            slipped = _apply_slippage(close, params.slippage_bps, is_buy=trade_manager.position.side == Side.SHORT)
            record = trade_manager.close_position(
                price=slipped,
                reason=sl_tp_reason,
                fee_pct=params.fee_pct,
            )
            if record:
                equity += record.pnl_usd

        # Compute Hurst only every N candles (expensive operation)
        should_compute = (candle_count % params.hurst_interval == 0) or last_hurst_result is None
        if should_compute:
            try:
                hurst_result = hurst_engine.compute_fast(prices)
                last_hurst_result = hurst_result
            except (ValueError, np.linalg.LinAlgError):
                equity_curve.append({"time": candle["open_time"], "equity": equity})
                continue

            # Detect regime
            regime_state = regime_detector.update(hurst_result.H)
            last_regime_state = regime_state

            # Compute volatility
            vol_state = vol_tracker.compute(prices)
            last_vol_state = vol_state

            # Generate signal
            signal = signal_generator.generate(regime_state, prices)
            last_signal = signal
        else:
            hurst_result = last_hurst_result
            regime_state = last_regime_state
            signal = last_signal
            vol_state = last_vol_state

        if hurst_result is None or regime_state is None or signal is None:
            equity_curve.append({"time": candle["open_time"], "equity": equity})
            continue

        if should_compute:
            hurst_history.append({
                "time": candle["open_time"],
                "H": hurst_result.H,
                "H_rs": hurst_result.H_rs,
                "regime": regime_state.regime.value,
                "signal": signal.action.value,
            })

        # Check drawdown guard
        dd_state = drawdown_guard.update(equity)
        if dd_state.is_breached and trade_manager.has_position:
            slipped = _apply_slippage(close, params.slippage_bps, is_buy=trade_manager.position.side == Side.SHORT)
            record = trade_manager.close_position(price=slipped, reason="drawdown_breaker", fee_pct=params.fee_pct)
            if record:
                equity += record.pnl_usd
            equity_curve.append({"time": candle["open_time"], "equity": equity})
            continue

        # Execute signal
        if signal.action == Action.CLOSE and trade_manager.has_position:
            slipped = _apply_slippage(close, params.slippage_bps, is_buy=trade_manager.position.side == Side.SHORT)
            record = trade_manager.close_position(price=slipped, reason="signal", fee_pct=params.fee_pct)
            if record:
                equity += record.pnl_usd

        elif signal.action == Action.FLAT and trade_manager.has_position:
            slipped = _apply_slippage(close, params.slippage_bps, is_buy=trade_manager.position.side == Side.SHORT)
            record = trade_manager.close_position(price=slipped, reason="regime_noise", fee_pct=params.fee_pct)
            if record:
                equity += record.pnl_usd

        elif signal.action in (Action.LONG, Action.SHORT) and not trade_manager.has_position:
            # Compute position size via Kelly (fee-adjusted)
            ps = position_sizer.compute(
                equity_usd=equity,
                win_prob=trade_manager.stats.win_rate,
                win_loss_ratio=trade_manager.stats.profit_factor,
                mean_return=trade_manager.stats.mean_return,
                volatility=vol_state.current_sigma if vol_state.current_sigma > 0 else 0.01,
                trade_count=trade_manager.stats.total_trades,
            )

            if ps.is_viable and ps.position_usd > 0:
                size_usd = ps.position_usd
                side = Side.LONG if signal.action == Action.LONG else Side.SHORT
                slipped = _apply_slippage(close, params.slippage_bps, is_buy=(side == Side.LONG))

                # Compute ATR for SL/TP
                atr = _compute_atr(prices, period=14)

                trade_manager.open_position(
                    side=side,
                    price=slipped,
                    size_usd=size_usd,
                    kelly_fraction=ps.kelly_adjusted,
                    hurst=hurst_result.H,
                    regime=regime_state.regime.value,
                    atr=atr,
                )

        # Track unrealized PnL
        unrealized = 0.0
        if trade_manager.has_position:
            pos = trade_manager.position
            if pos.side == Side.LONG:
                unrealized = pos.size_usd * ((close - pos.entry_price) / pos.entry_price)
            else:
                unrealized = pos.size_usd * ((pos.entry_price - close) / pos.entry_price)

        current_equity = equity + unrealized
        equity_curve.append({"time": candle["open_time"], "equity": current_equity})

    # Close any remaining position at last price
    if trade_manager.has_position and candles:
        last_close = candles[-1]["close"]
        record = trade_manager.close_position(price=last_close, reason="backtest_end", fee_pct=params.fee_pct)
        if record:
            equity += record.pnl_usd

    # Compute metrics
    metrics = _compute_metrics(
        equity_curve=equity_curve,
        trades=trade_manager.trade_history,
        initial_capital=params.initial_capital,
    )

    return BacktestResult(
        params=params,
        metrics=metrics,
        equity_curve=equity_curve,
        trades=trade_manager.trade_history,
        hurst_history=hurst_history,
    )


def _apply_slippage(price: float, slippage_bps: float, is_buy: bool) -> float:
    """Apply slippage to a fill price."""
    slip = price * slippage_bps / 10000
    return price + slip if is_buy else price - slip


def _compute_atr(prices: np.ndarray, period: int = 14) -> float:
    """Compute Average True Range from close prices (simplified)."""
    if len(prices) < period + 1:
        return float(np.std(np.diff(prices[-20:])))
    diffs = np.abs(np.diff(prices[-period - 1 :]))
    return float(np.mean(diffs))


def _compute_metrics(
    equity_curve: list[dict],
    trades: list[TradeRecord],
    initial_capital: float,
) -> BacktestMetrics:
    """Compute comprehensive backtest metrics."""
    if not equity_curve:
        return BacktestMetrics()

    equities = np.array([e["equity"] for e in equity_curve])

    final = equities[-1]
    total_return = final - initial_capital
    total_return_pct = total_return / initial_capital

    # Max drawdown
    peak = np.maximum.accumulate(equities)
    drawdowns = (peak - equities) / np.where(peak > 0, peak, 1.0)
    max_drawdown = float(np.max(drawdowns)) if len(drawdowns) > 0 else 0.0

    # Returns for Sharpe/Sortino
    if len(equities) > 1:
        returns = np.diff(equities) / equities[:-1]
        returns = returns[np.isfinite(returns)]
    else:
        returns = np.array([0.0])

    mean_ret = float(np.mean(returns)) if len(returns) > 0 else 0.0
    std_ret = float(np.std(returns, ddof=1)) if len(returns) > 1 else 1.0

    # Sharpe (annualized, assuming 1-min data → 525600 periods/year)
    periods_per_year = 525600
    sharpe = (mean_ret / std_ret * np.sqrt(periods_per_year)) if std_ret > 1e-15 else 0.0

    # Sortino (downside deviation)
    downside = returns[returns < 0]
    downside_std = float(np.std(downside, ddof=1)) if len(downside) > 1 else std_ret
    sortino = (mean_ret / downside_std * np.sqrt(periods_per_year)) if downside_std > 1e-15 else 0.0

    # Calmar
    calmar = (total_return_pct / max_drawdown) if max_drawdown > 1e-15 else 0.0

    # Trade stats
    total_trades = len(trades)
    wins = sum(1 for t in trades if t.pnl_usd > 0)
    win_rate = wins / total_trades if total_trades > 0 else 0.0

    total_win = sum(t.pnl_usd for t in trades if t.pnl_usd > 0)
    total_loss = sum(abs(t.pnl_usd) for t in trades if t.pnl_usd <= 0)
    profit_factor = total_win / total_loss if total_loss > 0 else 0.0

    avg_pnl = total_return / total_trades if total_trades > 0 else 0.0

    # Annualized return
    n_periods = len(equities)
    if n_periods > 1 and final > 0 and initial_capital > 0:
        years = n_periods / periods_per_year
        annualized = (final / initial_capital) ** (1 / years) - 1 if years > 0 else 0.0
    else:
        annualized = 0.0

    return BacktestMetrics(
        total_return=total_return,
        total_return_pct=total_return_pct,
        max_drawdown=max_drawdown,
        sharpe_ratio=float(sharpe),
        sortino_ratio=float(sortino),
        calmar_ratio=float(calmar),
        win_rate=win_rate,
        profit_factor=profit_factor,
        total_trades=total_trades,
        avg_trade_pnl=avg_pnl,
        annualized_return=float(annualized),
    )
