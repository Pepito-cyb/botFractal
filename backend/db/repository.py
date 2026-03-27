"""Database repository for CRUD operations."""

import json
import sqlite3
import uuid
from dataclasses import asdict
from datetime import datetime

from backend.engine.backtester import BacktestResult


class Repository:
    """Database access layer."""

    def __init__(self, conn: sqlite3.Connection):
        self.conn = conn

    # --- Klines ---

    def save_klines(self, symbol: str, interval: str, klines: list[dict]) -> int:
        """Save kline data, skipping duplicates."""
        saved = 0
        for k in klines:
            try:
                self.conn.execute(
                    """INSERT OR IGNORE INTO klines
                       (symbol, interval, open_time, open, high, low, close, volume, close_time)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (symbol, interval, k["open_time"], k["open"], k["high"],
                     k["low"], k["close"], k["volume"], k.get("close_time", k["open_time"])),
                )
                saved += 1
            except sqlite3.IntegrityError:
                pass
        self.conn.commit()
        return saved

    def get_klines(self, symbol: str, interval: str,
                   start_time: int | None = None, end_time: int | None = None) -> list[dict]:
        """Fetch klines from cache."""
        query = "SELECT * FROM klines WHERE symbol=? AND interval=?"
        params: list = [symbol, interval]
        if start_time:
            query += " AND open_time >= ?"
            params.append(start_time)
        if end_time:
            query += " AND open_time <= ?"
            params.append(end_time)
        query += " ORDER BY open_time ASC"
        rows = self.conn.execute(query, params).fetchall()
        return [dict(r) for r in rows]

    # --- Backtest Runs ---

    def create_backtest_run(self, run_id: str, symbol: str, start_date: str,
                            end_date: str, params_json: str) -> None:
        """Create a backtest run entry with status 'running'."""
        self.conn.execute(
            "INSERT INTO backtest_runs (id, symbol, start_date, end_date, params_json, status) "
            "VALUES (?, ?, ?, ?, ?, 'running')",
            (run_id, symbol, start_date, end_date, params_json),
        )
        self.conn.commit()

    def save_backtest_run(self, run_id: str, symbol: str, start_date: str, end_date: str,
                          params_json: str, result: BacktestResult) -> str:
        """Update a backtest run with results."""
        m = result.metrics
        self.conn.execute(
            """UPDATE backtest_runs SET
                status='completed',
                sharpe=?, sortino=?, max_drawdown=?, win_rate=?, profit_factor=?,
                total_trades=?, cagr=?, total_return_pct=?,
                equity_json=?, trades_json=?, hurst_json=?
               WHERE id=?""",
            (m.sharpe_ratio, m.sortino_ratio, m.max_drawdown, m.win_rate,
             m.profit_factor, m.total_trades, m.annualized_return, m.total_return_pct,
             json.dumps(result.equity_curve),
             json.dumps([_trade_to_dict(t) for t in result.trades]),
             json.dumps(result.hurst_history),
             run_id),
        )
        self.conn.commit()
        return run_id

    def get_backtest_run(self, run_id: str) -> dict | None:
        row = self.conn.execute("SELECT * FROM backtest_runs WHERE id=?", (run_id,)).fetchone()
        return dict(row) if row else None

    def list_backtest_runs(self) -> list[dict]:
        rows = self.conn.execute(
            "SELECT id, symbol, start_date, end_date, status, sharpe, max_drawdown, total_trades, created_at "
            "FROM backtest_runs ORDER BY created_at DESC"
        ).fetchall()
        return [dict(r) for r in rows]

    # --- Monte Carlo ---

    def save_montecarlo_run(self, run_id: str, result_dict: dict) -> None:
        self.conn.execute(
            """INSERT INTO montecarlo_runs
               (id, n_simulations, q_fitted, beta_fitted, status,
                returns_p5, returns_p25, returns_p50, returns_p75, returns_p95,
                max_dd_mean, max_dd_p95, ruin_probability, distribution_json)
               VALUES (?, ?, ?, ?, 'completed', ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (run_id, result_dict["n_simulations"], result_dict["q_fitted"],
             result_dict["beta_fitted"],
             result_dict["returns_p5"], result_dict["returns_p25"],
             result_dict["returns_p50"], result_dict["returns_p75"],
             result_dict["returns_p95"],
             result_dict["max_dd_mean"], result_dict["max_dd_p95"],
             result_dict["ruin_probability"],
             json.dumps(result_dict.get("return_distribution", []))),
        )
        self.conn.commit()

    def get_montecarlo_run(self, run_id: str) -> dict | None:
        row = self.conn.execute("SELECT * FROM montecarlo_runs WHERE id=?", (run_id,)).fetchone()
        return dict(row) if row else None

    # --- Walk-Forward ---

    def save_walkforward_run(self, run_id: str, symbol: str, start_date: str,
                              end_date: str, result_dict: dict) -> None:
        self.conn.execute(
            """INSERT INTO walkforward_runs
               (id, symbol, start_date, end_date, is_ratio, window_size, status,
                avg_degradation, avg_oos_sharpe, total_oos_trades, windows_json)
               VALUES (?, ?, ?, ?, ?, ?, 'completed', ?, ?, ?, ?)""",
            (run_id, symbol, start_date, end_date,
             result_dict.get("is_ratio", 0.8), result_dict.get("window_size", 0),
             result_dict["avg_degradation"], result_dict["avg_oos_sharpe"],
             result_dict["total_oos_trades"],
             json.dumps(result_dict.get("windows", []))),
        )
        self.conn.commit()

    def get_walkforward_run(self, run_id: str) -> dict | None:
        row = self.conn.execute("SELECT * FROM walkforward_runs WHERE id=?", (run_id,)).fetchone()
        return dict(row) if row else None


def _trade_to_dict(t) -> dict:
    """Convert TradeRecord to serializable dict."""
    return {
        "side": t.side,
        "entry_price": t.entry_price,
        "entry_time": t.entry_time,
        "exit_price": t.exit_price,
        "exit_time": t.exit_time,
        "size_usd": t.size_usd,
        "pnl_usd": t.pnl_usd,
        "pnl_pct": t.pnl_pct,
        "kelly_fraction": t.kelly_fraction,
        "hurst_at_entry": t.hurst_at_entry,
        "regime_at_entry": t.regime_at_entry,
        "exit_reason": t.exit_reason,
    }
