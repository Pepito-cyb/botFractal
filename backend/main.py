"""FastAPI application entry point."""

import json
import logging
import traceback
import uuid
from contextlib import asynccontextmanager

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("bot")

from fastapi import BackgroundTasks, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from backend.config import BotSettings
from backend.data.historical import date_to_ms, download_klines
from backend.db.models import init_db
from backend.db.repository import Repository
from backend.engine.backtester import BacktestParams, run_backtest
from backend.engine.monte_carlo import MonteCarloParams, run_monte_carlo
from backend.engine.walk_forward import WalkForwardParams, run_walk_forward

import numpy as np

settings = BotSettings()
db_conn = None
repo = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global db_conn, repo
    db_conn = init_db(settings.DB_PATH)
    repo = Repository(db_conn)
    yield
    if db_conn:
        db_conn.close()


app = FastAPI(title="Fractal Crypto Bot", version="1.0.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------- Request/Response Models ----------

class BacktestRequest(BaseModel):
    symbol: str = "BTCUSDT"
    start_date: str  # YYYY-MM-DD
    end_date: str
    initial_capital: float = 10000.0
    h_persistent: float = 0.60
    h_noise_low: float = 0.45
    h_noise_high: float = 0.55
    h_anti_persistent: float = 0.40
    kelly_cap: float = 0.5
    max_position_pct: float = 0.20
    price_window: int = 1024


class MonteCarloRequest(BaseModel):
    symbol: str = "BTCUSDT"
    start_date: str
    end_date: str
    n_simulations: int = 1000
    n_candles: int = 43200
    workers: int = 4


class WalkForwardRequest(BaseModel):
    symbol: str = "BTCUSDT"
    start_date: str
    end_date: str
    is_window_days: int = 30
    oos_window_days: int = 7


class BotConfigUpdate(BaseModel):
    symbol: str | None = None
    mode: str | None = None
    h_persistent: float | None = None
    h_noise_low: float | None = None
    h_noise_high: float | None = None
    h_anti_persistent: float | None = None
    kelly_cap: float | None = None
    max_position_pct: float | None = None
    max_drawdown_pct: float | None = None


# ---------- Dashboard Routes ----------

@app.get("/api/health")
def health():
    return {"status": "ok", "version": "1.0.0"}


@app.get("/api/config")
def get_config():
    row = db_conn.execute("SELECT * FROM bot_config WHERE id=1").fetchone()
    return dict(row) if row else {}


@app.put("/api/bot/config")
def update_config(update: BotConfigUpdate):
    updates = {k: v for k, v in update.model_dump().items() if v is not None}
    if not updates:
        raise HTTPException(400, "No fields to update")
    set_clause = ", ".join(f"{k}=?" for k in updates)
    values = list(updates.values())
    db_conn.execute(f"UPDATE bot_config SET {set_clause}, updated_at=datetime('now') WHERE id=1", values)
    db_conn.commit()
    return {"updated": list(updates.keys())}


# ---------- Backtest Routes ----------

@app.post("/api/backtest/run")
def launch_backtest(req: BacktestRequest, background_tasks: BackgroundTasks):
    run_id = str(uuid.uuid4())[:8]
    # Create the row immediately so the frontend can poll it
    repo.create_backtest_run(
        run_id=run_id,
        symbol=req.symbol,
        start_date=req.start_date,
        end_date=req.end_date,
        params_json=json.dumps(req.model_dump()),
    )
    background_tasks.add_task(_run_backtest_task, run_id, req)
    return {"id": run_id, "status": "running"}


def _run_backtest_task(run_id: str, req: BacktestRequest):
    try:
        logger.info(f"[{run_id}] Starting backtest {req.symbol} {req.start_date} -> {req.end_date}")

        # Download historical data
        start_ms = date_to_ms(req.start_date)
        end_ms = date_to_ms(req.end_date)
        logger.info(f"[{run_id}] Downloading klines...")
        klines = download_klines(req.symbol, "1m", start_ms, end_ms)
        logger.info(f"[{run_id}] Downloaded {len(klines)} klines")

        if not klines:
            db_conn.execute(
                "UPDATE backtest_runs SET status=? WHERE id=?",
                ("failed: no klines returned from Binance", run_id),
            )
            db_conn.commit()
            return

        # Cache klines
        repo.save_klines(req.symbol, "1m", klines)
        logger.info(f"[{run_id}] Klines cached. Running backtest...")

        # Run backtest
        params = BacktestParams(
            initial_capital=req.initial_capital,
            price_window=req.price_window,
            h_persistent=req.h_persistent,
            h_noise_low=req.h_noise_low,
            h_noise_high=req.h_noise_high,
            h_anti_persistent=req.h_anti_persistent,
            kelly_cap=req.kelly_cap,
            max_position_pct=req.max_position_pct,
        )
        result = run_backtest(klines, params)
        logger.info(f"[{run_id}] Backtest done: {result.metrics.total_trades} trades, return={result.metrics.total_return_pct:.4f}")

        repo.save_backtest_run(
            run_id=run_id,
            symbol=req.symbol,
            start_date=req.start_date,
            end_date=req.end_date,
            params_json=json.dumps(req.model_dump()),
            result=result,
        )
        logger.info(f"[{run_id}] Saved to DB as 'completed'")
    except Exception as e:
        logger.error(f"[{run_id}] FAILED: {e}\n{traceback.format_exc()}")
        db_conn.execute(
            "UPDATE backtest_runs SET status=? WHERE id=?",
            (f"failed: {e}", run_id),
        )
        db_conn.commit()


@app.get("/api/backtest/list")
def list_backtests():
    return repo.list_backtest_runs()


@app.get("/api/backtest/{run_id}")
def get_backtest(run_id: str):
    result = repo.get_backtest_run(run_id)
    if not result:
        raise HTTPException(404, "Backtest not found")
    # Parse JSON fields
    for field in ("equity_json", "trades_json", "hurst_json"):
        if result.get(field):
            result[field] = json.loads(result[field])
    return result


# ---------- Monte Carlo Routes ----------

@app.post("/api/montecarlo/run")
def launch_montecarlo(req: MonteCarloRequest, background_tasks: BackgroundTasks):
    run_id = str(uuid.uuid4())[:8]
    db_conn.execute(
        "INSERT INTO montecarlo_runs (id, n_simulations, status) VALUES (?, ?, 'running')",
        (run_id, req.n_simulations),
    )
    db_conn.commit()
    background_tasks.add_task(_run_montecarlo_task, run_id, req)
    return {"id": run_id, "status": "running"}


def _run_montecarlo_task(run_id: str, req: MonteCarloRequest):
    try:
        start_ms = date_to_ms(req.start_date)
        end_ms = date_to_ms(req.end_date)

        klines = repo.get_klines(req.symbol, "1m", start_ms, end_ms)
        if not klines:
            klines = download_klines(req.symbol, "1m", start_ms, end_ms)
            repo.save_klines(req.symbol, "1m", klines)

        prices = np.array([k["close"] for k in klines])
        returns = np.diff(np.log(prices))

        mc_params = MonteCarloParams(
            n_simulations=req.n_simulations,
            n_candles=req.n_candles,
            workers=req.workers,
        )
        result = run_monte_carlo(returns, base_price=prices[-1], params=mc_params)

        repo.save_montecarlo_run(run_id, {
            "n_simulations": result.n_simulations,
            "q_fitted": result.q_fitted,
            "beta_fitted": result.beta_fitted,
            "returns_p5": result.returns_p5,
            "returns_p25": result.returns_p25,
            "returns_p50": result.returns_p50,
            "returns_p75": result.returns_p75,
            "returns_p95": result.returns_p95,
            "max_dd_mean": result.max_dd_mean,
            "max_dd_p95": result.max_dd_p95,
            "ruin_probability": result.ruin_probability,
            "return_distribution": result.return_distribution[:200],
        })
    except Exception as e:
        db_conn.execute(
            "UPDATE montecarlo_runs SET status=? WHERE id=?",
            (f"failed: {e}", run_id),
        )
        db_conn.commit()


@app.get("/api/montecarlo/{run_id}")
def get_montecarlo(run_id: str):
    result = repo.get_montecarlo_run(run_id)
    if not result:
        raise HTTPException(404, "Monte Carlo run not found")
    if result.get("distribution_json"):
        result["distribution_json"] = json.loads(result["distribution_json"])
    return result


# ---------- Walk-Forward Routes ----------

@app.post("/api/walkforward/run")
def launch_walkforward(req: WalkForwardRequest, background_tasks: BackgroundTasks):
    run_id = str(uuid.uuid4())[:8]
    db_conn.execute(
        "INSERT INTO walkforward_runs (id, symbol, start_date, end_date, is_ratio, window_size, status) "
        "VALUES (?, ?, ?, ?, 0.8, 0, 'running')",
        (run_id, req.symbol, req.start_date, req.end_date),
    )
    db_conn.commit()
    background_tasks.add_task(_run_walkforward_task, run_id, req)
    return {"id": run_id, "status": "running"}


def _run_walkforward_task(run_id: str, req: WalkForwardRequest):
    try:
        start_ms = date_to_ms(req.start_date)
        end_ms = date_to_ms(req.end_date)

        klines = repo.get_klines(req.symbol, "1m", start_ms, end_ms)
        if not klines:
            klines = download_klines(req.symbol, "1m", start_ms, end_ms)
            repo.save_klines(req.symbol, "1m", klines)

        wf_params = WalkForwardParams(
            is_window_candles=req.is_window_days * 1440,
            oos_window_candles=req.oos_window_days * 1440,
            step_candles=req.oos_window_days * 1440,
        )
        result = run_walk_forward(klines, wf_params)

        windows_data = [
            {
                "window": w.window_index,
                "best_h": w.best_h_persistent,
                "best_kelly": w.best_kelly_cap,
                "is_sharpe": w.is_sharpe,
                "oos_sharpe": w.oos_sharpe,
                "is_return": w.is_return_pct,
                "oos_return": w.oos_return_pct,
                "degradation": w.degradation,
            }
            for w in result.windows
        ]

        repo.save_walkforward_run(run_id, req.symbol, req.start_date, req.end_date, {
            "is_ratio": wf_params.is_window_candles / (wf_params.is_window_candles + wf_params.oos_window_candles),
            "window_size": wf_params.is_window_candles + wf_params.oos_window_candles,
            "avg_degradation": result.avg_degradation,
            "avg_oos_sharpe": result.avg_oos_sharpe,
            "total_oos_trades": result.total_oos_trades,
            "windows": windows_data,
        })
    except Exception as e:
        db_conn.execute(
            "UPDATE walkforward_runs SET status=? WHERE id=?",
            (f"failed: {e}", run_id),
        )
        db_conn.commit()


@app.get("/api/walkforward/{run_id}")
def get_walkforward(run_id: str):
    result = repo.get_walkforward_run(run_id)
    if not result:
        raise HTTPException(404, "Walk-forward run not found")
    if result.get("windows_json"):
        result["windows_json"] = json.loads(result["windows_json"])
    return result


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host=settings.HOST, port=settings.PORT)
