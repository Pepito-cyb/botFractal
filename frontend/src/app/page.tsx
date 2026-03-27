"use client";

import Link from "next/link";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Badge } from "@/components/ui/badge";

export default function Dashboard() {
  return (
    <div className="min-h-screen p-6">
      <header className="mb-8">
        <h1 className="text-3xl font-bold">Fractal Crypto Bot</h1>
        <p className="text-muted-foreground mt-1">
          Hurst Exponent + Kelly Criterion Trading System
        </p>
      </header>

      <nav className="flex gap-4 mb-8">
        <Link href="/" className="text-primary font-medium border-b-2 border-primary pb-1">
          Dashboard
        </Link>
        <Link href="/backtest" className="text-muted-foreground hover:text-foreground">
          Backtest
        </Link>
        <Link href="/montecarlo" className="text-muted-foreground hover:text-foreground">
          Monte Carlo
        </Link>
        <Link href="/walkforward" className="text-muted-foreground hover:text-foreground">
          Walk-Forward
        </Link>
      </nav>

      <div className="grid grid-cols-1 md:grid-cols-4 gap-4 mb-8">
        <Card>
          <CardHeader className="pb-2">
            <CardTitle className="text-sm text-muted-foreground">Hurst Exponent (H)</CardTitle>
          </CardHeader>
          <CardContent>
            <div className="text-3xl font-mono font-bold text-yellow-400">--</div>
            <Badge variant="outline" className="mt-2">
              Waiting for data
            </Badge>
          </CardContent>
        </Card>

        <Card>
          <CardHeader className="pb-2">
            <CardTitle className="text-sm text-muted-foreground">Regime</CardTitle>
          </CardHeader>
          <CardContent>
            <div className="text-3xl font-bold text-muted-foreground">--</div>
            <p className="text-xs text-muted-foreground mt-2">
              H &gt; 0.60 = Persistent | 0.45-0.55 = Noise | H &lt; 0.40 = Anti-Persistent
            </p>
          </CardContent>
        </Card>

        <Card>
          <CardHeader className="pb-2">
            <CardTitle className="text-sm text-muted-foreground">Kelly Fraction</CardTitle>
          </CardHeader>
          <CardContent>
            <div className="text-3xl font-mono font-bold text-cyan-400">--</div>
            <p className="text-xs text-muted-foreground mt-2">Half-Kelly capped position size</p>
          </CardContent>
        </Card>

        <Card>
          <CardHeader className="pb-2">
            <CardTitle className="text-sm text-muted-foreground">Equity / PnL</CardTitle>
          </CardHeader>
          <CardContent>
            <div className="text-3xl font-mono font-bold text-emerald-400">--</div>
            <p className="text-xs text-muted-foreground mt-2">No active session</p>
          </CardContent>
        </Card>
      </div>

      <Card className="mb-8">
        <CardHeader>
          <CardTitle>Price Chart + Hurst Overlay</CardTitle>
        </CardHeader>
        <CardContent>
          <div className="h-96 flex items-center justify-center border border-dashed border-border rounded-lg">
            <p className="text-muted-foreground text-center">
              Connect to Binance WebSocket to display real-time chart.
              <br />
              Start the backend:{" "}
              <code className="bg-muted px-2 py-1 rounded text-sm text-foreground">
                py -3 -m uvicorn backend.main:app --reload
              </code>
            </p>
          </div>
        </CardContent>
      </Card>

      <Card>
        <CardHeader>
          <CardTitle>Trade History</CardTitle>
        </CardHeader>
        <CardContent>
          <div className="text-center py-8 text-muted-foreground">
            No trades yet. Run a backtest or start the live bot to see trades.
          </div>
        </CardContent>
      </Card>
    </div>
  );
}
