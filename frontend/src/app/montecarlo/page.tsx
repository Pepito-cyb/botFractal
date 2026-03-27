"use client";

import { useState } from "react";
import Link from "next/link";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { runMonteCarlo, getMonteCarlo } from "@/lib/api";

export default function MonteCarloPage() {
  const [symbol, setSymbol] = useState("BTCUSDT");
  const [startDate, setStartDate] = useState("2024-01-01");
  const [endDate, setEndDate] = useState("2024-03-01");
  const [nSims, setNSims] = useState("100");
  const [running, setRunning] = useState(false);
  const [result, setResult] = useState<Record<string, unknown> | null>(null);
  const [error, setError] = useState<string | null>(null);

  const handleRun = async () => {
    setRunning(true);
    setError(null);
    setResult(null);
    try {
      const { id } = await runMonteCarlo({
        symbol,
        start_date: startDate,
        end_date: endDate,
        n_simulations: parseInt(nSims),
      });

      let attempts = 0;
      while (attempts < 300) {
        await new Promise((r) => setTimeout(r, 10000));
        try {
          const data = await getMonteCarlo(id);
          if (data.status === "completed" || data.returns_p50) {
            setResult(data);
            break;
          }
          if (typeof data.status === "string" && data.status.startsWith("failed")) {
            setError(data.status as string);
            break;
          }
        } catch { /* still running */ }
        attempts++;
      }
    } catch (e) {
      setError(String(e));
    } finally {
      setRunning(false);
    }
  };

  return (
    <div className="min-h-screen p-6">
      <nav className="flex gap-4 mb-8">
        <Link href="/" className="text-muted-foreground hover:text-foreground">Dashboard</Link>
        <Link href="/backtest" className="text-muted-foreground hover:text-foreground">Backtest</Link>
        <Link href="/montecarlo" className="text-primary font-medium border-b-2 border-primary pb-1">Monte Carlo</Link>
        <Link href="/walkforward" className="text-muted-foreground hover:text-foreground">Walk-Forward</Link>
      </nav>

      <h1 className="text-2xl font-bold mb-6">Monte Carlo Simulation</h1>
      <p className="text-muted-foreground mb-6">
        Generates synthetic price paths using the q-Gaussian distribution (q ~ 1.5, matching BTC&apos;s fat tails)
        and runs the fractal strategy on each path.
      </p>

      <Card className="mb-6">
        <CardHeader><CardTitle>Configuration</CardTitle></CardHeader>
        <CardContent>
          <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
            <div>
              <label className="text-sm text-muted-foreground block mb-1">Symbol</label>
              <Input value={symbol} onChange={(e) => setSymbol(e.target.value)} />
            </div>
            <div>
              <label className="text-sm text-muted-foreground block mb-1">Start Date</label>
              <Input type="date" value={startDate} onChange={(e) => setStartDate(e.target.value)} />
            </div>
            <div>
              <label className="text-sm text-muted-foreground block mb-1">End Date</label>
              <Input type="date" value={endDate} onChange={(e) => setEndDate(e.target.value)} />
            </div>
            <div>
              <label className="text-sm text-muted-foreground block mb-1">Simulations</label>
              <Input type="number" value={nSims} onChange={(e) => setNSims(e.target.value)} />
            </div>
          </div>
          <Button className="mt-4" onClick={handleRun} disabled={running}>
            {running ? "Simulating..." : "Run Monte Carlo"}
          </Button>
          {error && <p className="text-destructive mt-2">{error}</p>}
        </CardContent>
      </Card>

      {result && (
        <>
          <div className="grid grid-cols-2 md:grid-cols-4 gap-4 mb-6">
            <Card>
              <CardContent className="pt-4">
                <p className="text-xs text-muted-foreground">q-Gaussian q</p>
                <p className="text-2xl font-mono font-bold text-purple-400">{(result.q_fitted as number)?.toFixed(3)}</p>
              </CardContent>
            </Card>
            <Card>
              <CardContent className="pt-4">
                <p className="text-xs text-muted-foreground">Ruin Probability</p>
                <p className="text-2xl font-mono font-bold text-red-400">
                  {((result.ruin_probability as number) * 100)?.toFixed(1)}%
                </p>
              </CardContent>
            </Card>
            <Card>
              <CardContent className="pt-4">
                <p className="text-xs text-muted-foreground">Median Return</p>
                <p className={`text-2xl font-mono font-bold ${(result.returns_p50 as number) >= 0 ? "text-emerald-400" : "text-red-400"}`}>
                  {((result.returns_p50 as number) * 100)?.toFixed(1)}%
                </p>
              </CardContent>
            </Card>
            <Card>
              <CardContent className="pt-4">
                <p className="text-xs text-muted-foreground">Max DD (95th pct)</p>
                <p className="text-2xl font-mono font-bold text-orange-400">
                  {((result.max_dd_p95 as number) * 100)?.toFixed(1)}%
                </p>
              </CardContent>
            </Card>
          </div>

          <Card>
            <CardHeader><CardTitle>Return Distribution (Confidence Intervals)</CardTitle></CardHeader>
            <CardContent>
              <div className="space-y-3">
                {[
                  { label: "5th Percentile (Worst Case)", value: result.returns_p5, color: "bg-red-500/20 text-red-400" },
                  { label: "25th Percentile", value: result.returns_p25, color: "bg-orange-500/20 text-orange-400" },
                  { label: "50th Percentile (Median)", value: result.returns_p50, color: "bg-yellow-500/20 text-yellow-300" },
                  { label: "75th Percentile", value: result.returns_p75, color: "bg-emerald-500/20 text-emerald-400" },
                  { label: "95th Percentile (Best Case)", value: result.returns_p95, color: "bg-green-500/20 text-green-400" },
                ].map((row) => (
                  <div key={row.label} className="flex items-center gap-4">
                    <span className="text-sm text-muted-foreground w-56">{row.label}</span>
                    <div className={`${row.color} px-3 py-1 rounded font-mono text-sm`}>
                      {((row.value as number) * 100)?.toFixed(2)}%
                    </div>
                  </div>
                ))}
              </div>
            </CardContent>
          </Card>
        </>
      )}
    </div>
  );
}
