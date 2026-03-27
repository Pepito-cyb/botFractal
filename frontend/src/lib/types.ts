export interface BotState {
  hurst: number;
  hurst_rs: number;
  regime: string;
  signal: string;
  kelly_fraction: number;
  position: {
    side: string;
    entry_price: number;
    size_usd: number;
    unrealized_pnl: number;
  } | null;
  equity: number;
  drawdown_pct: number;
}

export interface TradeRecord {
  side: string;
  entry_price: number;
  entry_time: string;
  exit_price: number;
  exit_time: string;
  size_usd: number;
  pnl_usd: number;
  pnl_pct: number;
  kelly_fraction: number;
  hurst_at_entry: number;
  regime_at_entry: string;
  exit_reason: string;
}

export interface BacktestMetrics {
  total_return: number;
  total_return_pct: number;
  max_drawdown: number;
  sharpe_ratio: number;
  sortino_ratio: number;
  calmar_ratio: number;
  win_rate: number;
  profit_factor: number;
  total_trades: number;
  avg_trade_pnl: number;
  annualized_return: number;
}

export interface BacktestRun {
  id: string;
  symbol: string;
  start_date: string;
  end_date: string;
  status: string;
  sharpe: number;
  sortino: number;
  max_drawdown: number;
  win_rate: number;
  profit_factor: number;
  total_trades: number;
  total_return_pct: number;
  equity_json: { time: number; equity: number }[];
  trades_json: TradeRecord[];
  hurst_json: { time: number; H: number; regime: string }[];
}

export interface MonteCarloRun {
  id: string;
  n_simulations: number;
  q_fitted: number;
  beta_fitted: number;
  status: string;
  returns_p5: number;
  returns_p25: number;
  returns_p50: number;
  returns_p75: number;
  returns_p95: number;
  max_dd_mean: number;
  max_dd_p95: number;
  ruin_probability: number;
  distribution_json: number[];
}

export interface WalkForwardWindow {
  window: number;
  best_h: number;
  best_kelly: number;
  is_sharpe: number;
  oos_sharpe: number;
  is_return: number;
  oos_return: number;
  degradation: number;
}

export interface WalkForwardRun {
  id: string;
  symbol: string;
  status: string;
  avg_degradation: number;
  avg_oos_sharpe: number;
  total_oos_trades: number;
  windows_json: WalkForwardWindow[];
}
