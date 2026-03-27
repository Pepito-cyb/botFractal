"use client";

import { useState } from "react";
import Link from "next/link";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from "@/components/ui/table";
import { runWalkForward, getWalkForward } from "@/lib/api";
import type { WalkForwardWindow } from "@/lib/types";

export default function WalkForwardPage() {
  const [symbol, setSymbol] = useState("BTCUSDT");
  const [startDate, setStartDate] = useState("2024-01-01");
  const [endDate, setEndDate] = useState("2024-06-01");
  const [isWindow, setIsWindow] = useState("30");
  const [oosWindow, setOosWindow] = useState("7");
  const [running, setRunning] = useState(false);
  const [result, setResult] = useState<Record<string, unknown> | null>(null);
  const [error, setError] = useState<string | null>(null);

  const handleRun = async () => {
    setRunning(true);
    setError(null);
    setResult(null);
    try {
      const { id } = await runWalkForward({
        symbol,
        start_date: startDate,
        end_date: endDate,
        is_window_days: parseInt(isWindow),
        oos_window_days: parseInt(oosWindow),
      });

      let attempts = 0;
      while (attempts < 300) {
        await new Promise((r) => setTimeout(r, 10000));
        try {
          const data = await getWalkForward(id);
          if (data.status === "completed" || data.avg_degradation) {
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

  const windows = (result?.windows_json as WalkForwardWindow[]) || [];

  return (
    <div className="min-h-screen p-6">
      <nav className="flex gap-4 mb-8">
        <Link href="/" className="text-muted-foreground hover:text-foreground">Dashboard</Link>
        <Link href="/backtest" className="text-muted-foreground hover:text-foreground">Backtest</Link>
        <Link href="/montecarlo" className="text-muted-foreground hover:text-foreground">Monte Carlo</Link>
        <Link href="/walkforward" className="text-primary font-medium border-b-2 border-primary pb-1">Walk-Forward</Link>
      </nav>

      <h1 className="text-2xl font-bold mb-6">Walk-Forward (OOS) Analysis</h1>
      <p className="text-muted-foreground mb-6">
        Splits data into rolling In-Sample / Out-of-Sample windows. Optimizes parameters on IS, validates on OOS.
      </p>

      <Card className="mb-6">
        <CardHeader><CardTitle>Configuration</CardTitle></CardHeader>
        <CardContent>
          <div className="grid grid-cols-2 md:grid-cols-5 gap-4">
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
              <label className="text-sm text-muted-foreground block mb-1">IS Window (days)</label>
              <Input type="number" value={isWindow} onChange={(e) => setIsWindow(e.target.value)} />
            </div>
            <div>
              <label className="text-sm text-muted-foreground block mb-1">OOS Window (days)</label>
              <Input type="number" value={oosWindow} onChange={(e) => setOosWindow(e.target.value)} />
            </div>
          </div>
          <Button className="mt-4" onClick={handleRun} disabled={running}>
            {running ? "Analyzing..." : "Run Walk-Forward"}
          </Button>
          {error && <p className="text-destructive mt-2">{error}</p>}
        </CardContent>
      </Card>

      {result && (
        <>
          <div className="grid grid-cols-3 gap-4 mb-6">
            <Card>
              <CardContent className="pt-4">
                <p className="text-xs text-muted-foreground">Avg Degradation</p>
                <p className={`text-2xl font-mono font-bold ${
                  (result.avg_degradation as number) > 0.5 ? "text-emerald-400" : "text-red-400"
                }`}>
                  {(result.avg_degradation as number)?.toFixed(3)}
                </p>
                <p className="text-xs text-muted-foreground mt-1">OOS/IS Sharpe ratio (1.0 = no degradation)</p>
              </CardContent>
            </Card>
            <Card>
              <CardContent className="pt-4">
                <p className="text-xs text-muted-foreground">Avg OOS Sharpe</p>
                <p className="text-2xl font-mono font-bold text-cyan-400">
                  {(result.avg_oos_sharpe as number)?.toFixed(3)}
                </p>
              </CardContent>
            </Card>
            <Card>
              <CardContent className="pt-4">
                <p className="text-xs text-muted-foreground">Total OOS Trades</p>
                <p className="text-2xl font-mono font-bold text-foreground">
                  {result.total_oos_trades as number}
                </p>
              </CardContent>
            </Card>
          </div>

          {windows.length > 0 && (
            <Card>
              <CardHeader><CardTitle>Per-Window Results (IS vs OOS)</CardTitle></CardHeader>
              <CardContent>
                <Table>
                  <TableHeader>
                    <TableRow>
                      <TableHead>Window</TableHead>
                      <TableHead>Best H</TableHead>
                      <TableHead>Best Kelly</TableHead>
                      <TableHead>IS Sharpe</TableHead>
                      <TableHead>OOS Sharpe</TableHead>
                      <TableHead>IS Return</TableHead>
                      <TableHead>OOS Return</TableHead>
                      <TableHead>Degradation</TableHead>
                    </TableRow>
                  </TableHeader>
                  <TableBody>
                    {windows.map((w) => (
                      <TableRow key={w.window}>
                        <TableCell>#{w.window + 1}</TableCell>
                        <TableCell className="font-mono">{w.best_h?.toFixed(2)}</TableCell>
                        <TableCell className="font-mono">{w.best_kelly?.toFixed(2)}</TableCell>
                        <TableCell className="font-mono">{w.is_sharpe?.toFixed(3)}</TableCell>
                        <TableCell className="font-mono">{w.oos_sharpe?.toFixed(3)}</TableCell>
                        <TableCell className={`font-mono ${w.is_return >= 0 ? "text-emerald-400" : "text-red-400"}`}>
                          {(w.is_return * 100)?.toFixed(2)}%
                        </TableCell>
                        <TableCell className={`font-mono ${w.oos_return >= 0 ? "text-emerald-400" : "text-red-400"}`}>
                          {(w.oos_return * 100)?.toFixed(2)}%
                        </TableCell>
                        <TableCell className={`font-mono ${w.degradation > 0.5 ? "text-emerald-400" : "text-red-400"}`}>
                          {w.degradation?.toFixed(3)}
                        </TableCell>
                      </TableRow>
                    ))}
                  </TableBody>
                </Table>
              </CardContent>
            </Card>
          )}
        </>
      )}
    </div>
  );
}
