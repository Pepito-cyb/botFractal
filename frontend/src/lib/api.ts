const API_BASE = process.env.NEXT_PUBLIC_API_URL || "";

async function fetchJSON<T>(path: string, options?: RequestInit): Promise<T> {
  const res = await fetch(`${API_BASE}${path}`, {
    ...options,
    headers: { "Content-Type": "application/json", ...options?.headers },
  });
  if (!res.ok) {
    throw new Error(`API error ${res.status}: ${await res.text()}`);
  }
  return res.json();
}

// Health
export const getHealth = () => fetchJSON<{ status: string }>("/api/health");

// Config
export const getConfig = () => fetchJSON<Record<string, unknown>>("/api/config");
export const updateConfig = (data: Record<string, unknown>) =>
  fetchJSON("/api/bot/config", { method: "PUT", body: JSON.stringify(data) });

// Backtest
export const runBacktest = (data: {
  symbol: string;
  start_date: string;
  end_date: string;
  initial_capital?: number;
  h_persistent?: number;
  kelly_cap?: number;
  price_window?: number;
}) => fetchJSON<{ id: string }>("/api/backtest/run", { method: "POST", body: JSON.stringify(data) });

export const getBacktest = (id: string) => fetchJSON<Record<string, unknown>>(`/api/backtest/${id}`);
export const listBacktests = () => fetchJSON<Record<string, unknown>[]>("/api/backtest/list");

// Monte Carlo
export const runMonteCarlo = (data: {
  symbol: string;
  start_date: string;
  end_date: string;
  n_simulations?: number;
}) => fetchJSON<{ id: string }>("/api/montecarlo/run", { method: "POST", body: JSON.stringify(data) });

export const getMonteCarlo = (id: string) => fetchJSON<Record<string, unknown>>(`/api/montecarlo/${id}`);

// Walk-Forward
export const runWalkForward = (data: {
  symbol: string;
  start_date: string;
  end_date: string;
  is_window_days?: number;
  oos_window_days?: number;
}) => fetchJSON<{ id: string }>("/api/walkforward/run", { method: "POST", body: JSON.stringify(data) });

export const getWalkForward = (id: string) => fetchJSON<Record<string, unknown>>(`/api/walkforward/${id}`);
