"""
Bot configuration using Pydantic Settings.

Three-layer priority: Runtime DB > .env > Defaults
"""

from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class BotSettings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_prefix="BOT_")

    # Exchange
    BINANCE_API_KEY: str = ""
    BINANCE_API_SECRET: str = ""
    SYMBOL: str = "BTCUSDT"
    MODE: Literal["paper", "live", "testnet"] = "paper"
    BINANCE_TESTNET: bool = False  # Use testnet URLs (demo account)

    # Fractal analysis
    PRICE_WINDOW: int = 1024
    DFA_Q_RANGE_MIN: float = -5.0
    DFA_Q_RANGE_MAX: float = 5.0
    DFA_Q_STEP: float = 0.5
    DFA_MIN_SCALE: int = 10
    DFA_NUM_SCALES: int = 20

    # Regime thresholds (Peters interpretation)
    H_PERSISTENT: float = 0.60
    H_NOISE_LOW: float = 0.45
    H_NOISE_HIGH: float = 0.55
    H_ANTI_PERSISTENT: float = 0.40
    REGIME_HYSTERESIS: float = 0.02
    REGIME_DEBOUNCE_TICKS: int = 3

    # Kelly Criterion (Thorp)
    KELLY_CAP: float = 0.5  # Half-Kelly
    MIN_EDGE: float = 0.01
    MAX_POSITION_PCT: float = 0.20
    MIN_TRADES_FOR_FULL_KELLY: int = 30
    BOOTSTRAP_POSITION_PCT: float = 0.05

    # Risk
    MAX_DRAWDOWN_PCT: float = 0.15
    RISK_FREE_RATE: float = 0.05

    # Trend detection (SMA crossover)
    SMA_FAST: int = 20
    SMA_SLOW: int = 50

    # Volatility
    VOL_SHORT_WINDOW: int = 60
    VOL_LONG_WINDOW: int = 1440
    VOL_SPIKE_THRESHOLD: float = 2.0

    # Database
    DB_PATH: str = "data/bot.db"

    # Server
    HOST: str = "0.0.0.0"
    PORT: int = 8000
    CORS_ORIGINS: list[str] = ["http://localhost:3000"]

    # Backtest
    BACKTEST_FEE_PCT: float = 0.001  # 0.1% per trade
    BACKTEST_SLIPPAGE_BPS: float = 5.0  # 5 basis points

    # Monte Carlo
    MC_DEFAULT_SIMS: int = 1000
    MC_WORKERS: int = 4

    # Walk-Forward
    WF_DEFAULT_IS_RATIO: float = 0.8
