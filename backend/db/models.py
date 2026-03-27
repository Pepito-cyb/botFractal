"""SQLite database schema and initialization."""

import sqlite3
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS klines (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    symbol      TEXT NOT NULL,
    interval    TEXT NOT NULL,
    open_time   INTEGER NOT NULL,
    open        REAL NOT NULL,
    high        REAL NOT NULL,
    low         REAL NOT NULL,
    close       REAL NOT NULL,
    volume      REAL NOT NULL,
    close_time  INTEGER NOT NULL,
    UNIQUE(symbol, interval, open_time)
);
CREATE INDEX IF NOT EXISTS idx_klines_lookup ON klines(symbol, interval, open_time);

CREATE TABLE IF NOT EXISTS trades (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id      TEXT NOT NULL,
    symbol          TEXT NOT NULL,
    side            TEXT NOT NULL,
    entry_time      TEXT NOT NULL,
    entry_price     REAL NOT NULL,
    exit_time       TEXT,
    exit_price      REAL,
    size_usd        REAL NOT NULL,
    size_qty        REAL NOT NULL,
    kelly_fraction  REAL NOT NULL,
    hurst_at_entry  REAL NOT NULL,
    regime_at_entry TEXT NOT NULL,
    pnl_usd         REAL,
    pnl_pct         REAL,
    exit_reason     TEXT,
    is_backtest     INTEGER DEFAULT 0,
    created_at      TEXT DEFAULT (datetime('now'))
);
CREATE INDEX IF NOT EXISTS idx_trades_session ON trades(session_id, entry_time);

CREATE TABLE IF NOT EXISTS signals (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id      TEXT NOT NULL,
    timestamp       TEXT NOT NULL,
    symbol          TEXT NOT NULL,
    price           REAL NOT NULL,
    hurst_dfa       REAL,
    hurst_rs        REAL,
    delta_h         REAL,
    regime          TEXT NOT NULL,
    signal_action   TEXT NOT NULL,
    kelly_fraction  REAL,
    volatility      REAL,
    equity          REAL,
    drawdown_pct    REAL,
    is_backtest     INTEGER DEFAULT 0,
    created_at      TEXT DEFAULT (datetime('now'))
);
CREATE INDEX IF NOT EXISTS idx_signals_session ON signals(session_id, timestamp);

CREATE TABLE IF NOT EXISTS backtest_runs (
    id              TEXT PRIMARY KEY,
    symbol          TEXT NOT NULL,
    start_date      TEXT NOT NULL,
    end_date        TEXT NOT NULL,
    params_json     TEXT NOT NULL,
    status          TEXT DEFAULT 'running',
    sharpe          REAL,
    sortino         REAL,
    max_drawdown    REAL,
    win_rate        REAL,
    profit_factor   REAL,
    total_trades    INTEGER,
    cagr            REAL,
    total_return_pct REAL,
    equity_json     TEXT,
    trades_json     TEXT,
    hurst_json      TEXT,
    created_at      TEXT DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS montecarlo_runs (
    id                  TEXT PRIMARY KEY,
    base_backtest_id    TEXT,
    n_simulations       INTEGER NOT NULL,
    q_fitted            REAL,
    beta_fitted         REAL,
    status              TEXT DEFAULT 'running',
    returns_p5          REAL,
    returns_p25         REAL,
    returns_p50         REAL,
    returns_p75         REAL,
    returns_p95         REAL,
    max_dd_mean         REAL,
    max_dd_p95          REAL,
    ruin_probability    REAL,
    distribution_json   TEXT,
    created_at          TEXT DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS walkforward_runs (
    id              TEXT PRIMARY KEY,
    symbol          TEXT NOT NULL,
    start_date      TEXT NOT NULL,
    end_date        TEXT NOT NULL,
    is_ratio        REAL NOT NULL,
    window_size     INTEGER NOT NULL,
    status          TEXT DEFAULT 'running',
    avg_degradation REAL,
    avg_oos_sharpe  REAL,
    total_oos_trades INTEGER,
    windows_json    TEXT,
    created_at      TEXT DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS bot_config (
    id                      INTEGER PRIMARY KEY CHECK (id = 1),
    symbol                  TEXT DEFAULT 'BTCUSDT',
    mode                    TEXT DEFAULT 'paper',
    price_window_size       INTEGER DEFAULT 1024,
    h_persistent_threshold  REAL DEFAULT 0.60,
    h_noise_low             REAL DEFAULT 0.45,
    h_noise_high            REAL DEFAULT 0.55,
    h_antipersist_threshold REAL DEFAULT 0.40,
    kelly_cap               REAL DEFAULT 0.5,
    max_position_pct        REAL DEFAULT 0.20,
    max_drawdown_pct        REAL DEFAULT 0.15,
    updated_at              TEXT DEFAULT (datetime('now'))
);
"""


def init_db(db_path: str) -> sqlite3.Connection:
    """Initialize database and create tables if they don't exist."""
    Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.executescript(SCHEMA)
    # Ensure bot_config has exactly one row
    conn.execute("INSERT OR IGNORE INTO bot_config (id) VALUES (1)")
    conn.commit()
    return conn
