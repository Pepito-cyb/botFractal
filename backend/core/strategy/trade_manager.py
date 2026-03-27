"""
Trade Manager: position lifecycle state machine.

Handles opening, adjusting, and closing positions with
ATR-based stop-loss and take-profit.
"""

from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum

import numpy as np


class PositionState(str, Enum):
    IDLE = "IDLE"
    OPEN = "OPEN"


class Side(str, Enum):
    LONG = "LONG"
    SHORT = "SHORT"


@dataclass
class Position:
    side: Side
    entry_price: float
    entry_time: datetime
    size_usd: float
    size_qty: float
    kelly_fraction: float
    hurst_at_entry: float
    regime_at_entry: str
    stop_loss: float | None = None
    take_profit: float | None = None


@dataclass
class TradeRecord:
    side: str
    entry_price: float
    entry_time: str
    exit_price: float
    exit_time: str
    size_usd: float
    size_qty: float
    kelly_fraction: float
    hurst_at_entry: float
    regime_at_entry: str
    pnl_usd: float
    pnl_pct: float
    exit_reason: str


@dataclass
class TradeStats:
    """Rolling trade statistics for Kelly input."""
    total_trades: int = 0
    wins: int = 0
    losses: int = 0
    total_win_amount: float = 0.0
    total_loss_amount: float = 0.0

    @property
    def win_rate(self) -> float:
        if self.total_trades == 0:
            return 0.55  # Optimistic prior to allow first trades
        return self.wins / self.total_trades

    @property
    def avg_win(self) -> float:
        if self.wins == 0:
            return 1.5  # Prior: avg win 1.5x avg loss
        return self.total_win_amount / self.wins

    @property
    def avg_loss(self) -> float:
        return self.total_loss_amount / self.losses if self.losses > 0 else 1.0

    @property
    def profit_factor(self) -> float:
        if self.total_trades == 0:
            return 1.5  # Prior: assume 1.5 profit factor to allow first trades
        if self.avg_loss == 0:
            return 1.0
        return self.avg_win / self.avg_loss if self.avg_win > 0 else 1.0

    @property
    def mean_return(self) -> float:
        if self.total_trades == 0:
            return 0.0
        return (self.total_win_amount - self.total_loss_amount) / self.total_trades


class TradeManager:
    """Manages position lifecycle."""

    def __init__(self, atr_sl_mult: float = 2.0, atr_tp_mult: float = 3.0):
        self.atr_sl_mult = atr_sl_mult
        self.atr_tp_mult = atr_tp_mult
        self._position: Position | None = None
        self._stats = TradeStats()
        self._trade_history: list[TradeRecord] = []

    @property
    def has_position(self) -> bool:
        return self._position is not None

    @property
    def position(self) -> Position | None:
        return self._position

    @property
    def stats(self) -> TradeStats:
        return self._stats

    @property
    def trade_history(self) -> list[TradeRecord]:
        return self._trade_history

    def open_position(
        self,
        side: Side,
        price: float,
        size_usd: float,
        kelly_fraction: float,
        hurst: float,
        regime: str,
        atr: float | None = None,
        timestamp: datetime | None = None,
    ) -> Position:
        """Open a new position."""
        if self._position is not None:
            raise RuntimeError("Already have an open position")

        ts = timestamp or datetime.now(timezone.utc)
        qty = size_usd / price

        position = Position(
            side=side,
            entry_price=price,
            entry_time=ts,
            size_usd=size_usd,
            size_qty=qty,
            kelly_fraction=kelly_fraction,
            hurst_at_entry=hurst,
            regime_at_entry=regime,
        )

        if atr and atr > 0:
            if side == Side.LONG:
                position.stop_loss = price - atr * self.atr_sl_mult
                position.take_profit = price + atr * self.atr_tp_mult
            else:
                position.stop_loss = price + atr * self.atr_sl_mult
                position.take_profit = price - atr * self.atr_tp_mult

        self._position = position
        return position

    def close_position(
        self,
        price: float,
        reason: str,
        timestamp: datetime | None = None,
        fee_pct: float = 0.001,
    ) -> TradeRecord | None:
        """Close the current position."""
        if self._position is None:
            return None

        pos = self._position
        ts = timestamp or datetime.now(timezone.utc)

        if pos.side == Side.LONG:
            pnl_pct = (price - pos.entry_price) / pos.entry_price - fee_pct * 2
        else:
            pnl_pct = (pos.entry_price - price) / pos.entry_price - fee_pct * 2

        pnl_usd = pos.size_usd * pnl_pct

        record = TradeRecord(
            side=pos.side.value,
            entry_price=pos.entry_price,
            entry_time=pos.entry_time.isoformat(),
            exit_price=price,
            exit_time=ts.isoformat(),
            size_usd=pos.size_usd,
            size_qty=pos.size_qty,
            kelly_fraction=pos.kelly_fraction,
            hurst_at_entry=pos.hurst_at_entry,
            regime_at_entry=pos.regime_at_entry,
            pnl_usd=pnl_usd,
            pnl_pct=pnl_pct,
            exit_reason=reason,
        )

        self._trade_history.append(record)
        self._update_stats(record)
        self._position = None

        return record

    def check_stop_loss_take_profit(self, current_price: float) -> str | None:
        """Check if SL/TP is hit. Returns exit reason or None."""
        if self._position is None:
            return None

        pos = self._position
        if pos.stop_loss is not None:
            if pos.side == Side.LONG and current_price <= pos.stop_loss:
                return "stop_loss"
            if pos.side == Side.SHORT and current_price >= pos.stop_loss:
                return "stop_loss"

        if pos.take_profit is not None:
            if pos.side == Side.LONG and current_price >= pos.take_profit:
                return "take_profit"
            if pos.side == Side.SHORT and current_price <= pos.take_profit:
                return "take_profit"

        return None

    def _update_stats(self, record: TradeRecord) -> None:
        self._stats.total_trades += 1
        if record.pnl_usd > 0:
            self._stats.wins += 1
            self._stats.total_win_amount += record.pnl_usd
        else:
            self._stats.losses += 1
            self._stats.total_loss_amount += abs(record.pnl_usd)

    def reset(self) -> None:
        self._position = None
        self._stats = TradeStats()
        self._trade_history = []
