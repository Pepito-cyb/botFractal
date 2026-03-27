"use client";

import { useState } from "react";
import Link from "next/link";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Badge } from "@/components/ui/badge";
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from "@/components/ui/table";
import { runBacktest, getBacktest } from "@/lib/api";

export default function BacktestPage() {
  const [symbol, setSymbol] = useState("BTCUSDT");
  const [startDate, setStartDate] = useState("2024-10-01");
  const [endDate, setEndDate] = useState("2024-11-01");
  const [capital, setCapital] = useState("10000");
  const [hPersistent, setHPersistent] = useState("0.52");
  const [running, setRunning] = useState(false);
  const [result, setResult] = useState<Record<string, unknown> | null>(null);
  const [error, setError] = useState<string | null>(null);

  const handleRun = async () => {
    setRunning(true);
    setError(null);
    setResult(null);
    try {
      const { id } = await runBacktest({
        symbol,
        start_date: startDate,
        end_date: endDate,
        initial_capital: parseFloat(capital),
        h_persistent: parseFloat(hPersistent),
      });

      let attempts = 0;
      while (attempts < 120) {
        await new Promise((r) => setTimeout(r, 5000));
        try {
          const data = await getBacktest(id);
          if (data.status === "completed" || (data.equity_json && (data.equity_json as unknown[]).length > 0)) {
            setResult(data);
            break;
          }
          if (typeof data.status === "string" && data.status.startsWith("failed")) {
            setError(data.status as string);
            break;
          }
        } catch {
          // Still running
        }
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
        <Link href="/backtest" className="text-primary font-medium border-b-2 border-primary pb-1">Backtest</Link>
        <Link href="/montecarlo" className="text-muted-foreground hover:text-foreground">Monte Carlo</Link>
        <Link href="/walkforward" className="text-muted-foreground hover:text-foreground">Walk-Forward</Link>
      </nav>

      <h1 className="text-2xl font-bold mb-6">Backtesting</h1>

      <Card className="mb-6">
        <CardHeader>
          <CardTitle>Configuration</CardTitle>
        </CardHeader>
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
              <label className="text-sm text-muted-foreground block mb-1">Capital (USD)</label>
              <Input type="number" value={capital} onChange={(e) => setCapital(e.target.value)} />
            </div>
            <div>
              <label className="text-sm text-muted-foreground block mb-1">H Persistent</label>
              <Input type="number" step="0.01" value={hPersistent} onChange={(e) => setHPersistent(e.target.value)} />
            </div>
          </div>
          <Button className="mt-4" onClick={handleRun} disabled={running}>
            {running ? "Running..." : "Run Backtest"}
          </Button>
          {error && <p className="text-destructive mt-2">{error}</p>}
        </CardContent>
      </Card>

      {result && (
        <>
          <div className="grid grid-cols-2 md:grid-cols-5 gap-4 mb-6">
            {[
              { label: "Total Return", value: `${((result.total_return_pct as number) * 100).toFixed(2)}%`, color: (result.total_return_pct as number) >= 0 ? "text-emerald-400" : "text-red-400" },
              { label: "Max Drawdown", value: `${((result.max_drawdown as number) * 100).toFixed(2)}%`, color: "text-red-400" },
              { label: "Sharpe Ratio", value: (result.sharpe as number)?.toFixed(3), color: "text-cyan-400" },
              { label: "Win Rate", value: `${((result.win_rate as number) * 100).toFixed(1)}%`, color: "text-yellow-400" },
              { label: "Total Trades", value: String(result.total_trades), color: "text-foreground" },
            ].map((m) => (
              <Card key={m.label}>
                <CardContent className="pt-4">
                  <p className="text-xs text-muted-foreground">{m.label}</p>
                  <p className={`text-2xl font-mono font-bold ${m.color}`}>{m.value}</p>
                </CardContent>
              </Card>
            ))}
          </div>

          {result.trades_json && (
            <Card>
              <CardHeader><CardTitle>Trades</CardTitle></CardHeader>
              <CardContent>
                <Table>
                  <TableHeader>
                    <TableRow>
                      <TableHead>Side</TableHead>
                      <TableHead>Entry</TableHead>
                      <TableHead>Exit</TableHead>
                      <TableHead>PnL</TableHead>
                      <TableHead>Kelly</TableHead>
                      <TableHead>Hurst</TableHead>
                      <TableHead>Reason</TableHead>
                    </TableRow>
                  </TableHeader>
                  <TableBody>
                    {(result.trades_json as Record<string, unknown>[]).slice(0, 50).map((t, i) => (
                      <TableRow key={i}>
                        <TableCell>
                          <Badge variant={t.side === "LONG" ? "default" : "destructive"}>
                            {t.side as string}
                          </Badge>
                        </TableCell>
                        <TableCell className="font-mono">{(t.entry_price as number)?.toFixed(2)}</TableCell>
                        <TableCell className="font-mono">{(t.exit_price as number)?.toFixed(2)}</TableCell>
                        <TableCell className={`font-mono ${(t.pnl_usd as number) >= 0 ? "text-emerald-400" : "text-red-400"}`}>
                          ${(t.pnl_usd as number)?.toFixed(2)}
                        </TableCell>
                        <TableCell className="font-mono">{((t.kelly_fraction as number) * 100)?.toFixed(1)}%</TableCell>
                        <TableCell className="font-mono">{(t.hurst_at_entry as number)?.toFixed(3)}</TableCell>
                        <TableCell className="text-muted-foreground">{t.exit_reason as string}</TableCell>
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
