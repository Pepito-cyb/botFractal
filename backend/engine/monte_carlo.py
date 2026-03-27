"""
Monte Carlo Simulation Engine.

Generates N synthetic price paths using q-Gaussian distribution
(Tang et al. 2024) and runs the strategy on each path to produce
confidence intervals for returns, drawdowns, and ruin probability.
"""

from dataclasses import dataclass, field
from multiprocessing import Pool

import numpy as np

from backend.core.fractal.q_gaussian import fit_q_gaussian, sample_q_gaussian
from backend.engine.backtester import BacktestParams, BacktestResult, run_backtest


@dataclass
class MonteCarloParams:
    n_simulations: int = 1000
    n_candles: int = 43200  # 30 days of 1-min data
    workers: int = 4
    ruin_threshold: float = 0.5  # Equity < 50% of initial = ruin
    backtest_params: BacktestParams = field(default_factory=BacktestParams)


@dataclass
class MonteCarloResult:
    n_simulations: int
    q_fitted: float
    beta_fitted: float
    # Return distribution percentiles
    returns_p5: float = 0.0
    returns_p25: float = 0.0
    returns_p50: float = 0.0
    returns_p75: float = 0.0
    returns_p95: float = 0.0
    # Drawdown distribution
    max_dd_mean: float = 0.0
    max_dd_p95: float = 0.0
    # Ruin probability
    ruin_probability: float = 0.0
    # Raw distributions
    return_distribution: list[float] = field(default_factory=list)
    drawdown_distribution: list[float] = field(default_factory=list)


def run_monte_carlo(
    historical_returns: np.ndarray,
    base_price: float = 50000.0,
    params: MonteCarloParams | None = None,
) -> MonteCarloResult:
    """Run Monte Carlo simulation.

    Args:
        historical_returns: Array of historical log returns for q-Gaussian fitting.
        base_price: Starting price for synthetic paths.
        params: Simulation configuration.

    Returns:
        MonteCarloResult with confidence intervals and distributions.
    """
    if params is None:
        params = MonteCarloParams()

    # Step 1: Fit q-Gaussian to historical returns
    fit = fit_q_gaussian(historical_returns)

    # Step 2: Generate synthetic paths and run strategy
    sim_args = [
        (fit.q, fit.beta, base_price, params.n_candles, params.backtest_params, seed)
        for seed in range(params.n_simulations)
    ]

    # Run simulations (use sequential for small N, parallel for large)
    if params.n_simulations <= 10 or params.workers <= 1:
        results = [_run_single_sim(args) for args in sim_args]
    else:
        with Pool(processes=params.workers) as pool:
            results = pool.map(_run_single_sim, sim_args)

    # Step 3: Aggregate results
    returns = [r[0] for r in results if r is not None]
    drawdowns = [r[1] for r in results if r is not None]

    if not returns:
        return MonteCarloResult(
            n_simulations=params.n_simulations,
            q_fitted=fit.q,
            beta_fitted=fit.beta,
        )

    returns_arr = np.array(returns)
    dd_arr = np.array(drawdowns)

    ruin_count = np.sum(returns_arr < -(1 - params.ruin_threshold))

    return MonteCarloResult(
        n_simulations=len(returns),
        q_fitted=fit.q,
        beta_fitted=fit.beta,
        returns_p5=float(np.percentile(returns_arr, 5)),
        returns_p25=float(np.percentile(returns_arr, 25)),
        returns_p50=float(np.percentile(returns_arr, 50)),
        returns_p75=float(np.percentile(returns_arr, 75)),
        returns_p95=float(np.percentile(returns_arr, 95)),
        max_dd_mean=float(np.mean(dd_arr)),
        max_dd_p95=float(np.percentile(dd_arr, 95)),
        ruin_probability=float(ruin_count / len(returns)),
        return_distribution=returns_arr.tolist(),
        drawdown_distribution=dd_arr.tolist(),
    )


def _run_single_sim(
    args: tuple,
) -> tuple[float, float] | None:
    """Run a single simulation. Returns (total_return_pct, max_drawdown)."""
    q, beta, base_price, n_candles, bt_params, seed = args

    try:
        rng = np.random.default_rng(seed)

        # Generate synthetic returns from q-Gaussian
        synthetic_returns = sample_q_gaussian(q, beta, size=n_candles)

        # Build synthetic price series
        prices = np.zeros(n_candles + 1)
        prices[0] = base_price
        for i in range(n_candles):
            prices[i + 1] = prices[i] * (1 + synthetic_returns[i])
            prices[i + 1] = max(prices[i + 1], 1.0)  # Floor at $1

        # Convert to candle format
        candles = []
        for i in range(1, len(prices)):
            candles.append({
                "open_time": i,
                "open": prices[i - 1],
                "high": max(prices[i - 1], prices[i]) * 1.001,
                "low": min(prices[i - 1], prices[i]) * 0.999,
                "close": prices[i],
                "volume": 100.0,
            })

        result = run_backtest(candles, bt_params)
        return (result.metrics.total_return_pct, result.metrics.max_drawdown)

    except Exception:
        return None
