"""Download historical klines from Binance REST API."""

import time
from datetime import datetime

import requests

# Binance API base URLs
BINANCE_URLS = {
    "production": "https://api.binance.com",
    "testnet_spot": "https://testnet.binance.vision",
    "testnet_futures": "https://testnet.binancefuture.com",
}

# WebSocket URLs (for live trading)
BINANCE_WS_URLS = {
    "production": "wss://stream.binance.com:9443/ws",
    "testnet_spot": "wss://testnet.binance.vision/ws",
    "testnet_futures": "wss://stream.binancefuture.com/ws",
}


def download_klines(
    symbol: str,
    interval: str = "1m",
    start_time: int | None = None,
    end_time: int | None = None,
    limit: int = 1000,
    testnet: bool = False,
) -> list[dict]:
    """Download historical klines from Binance.

    Args:
        symbol: Trading pair (e.g., "BTCUSDT").
        interval: Candle interval (e.g., "1m", "5m", "1h").
        start_time: Start timestamp in ms.
        end_time: End timestamp in ms.
        limit: Max candles per request (Binance max 1000).
        testnet: If True, use testnet URL (demo account data).

    Returns:
        List of candle dicts sorted by open_time.
    """
    base = BINANCE_URLS["testnet_spot"] if testnet else BINANCE_URLS["production"]
    url = f"{base}/api/v3/klines"
    all_klines: list[dict] = []
    current_start = start_time

    while True:
        params: dict = {
            "symbol": symbol,
            "interval": interval,
            "limit": limit,
        }
        if current_start:
            params["startTime"] = current_start
        if end_time:
            params["endTime"] = end_time

        response = requests.get(url, params=params, timeout=30)
        response.raise_for_status()
        data = response.json()

        if not data:
            break

        for k in data:
            all_klines.append({
                "open_time": k[0],
                "open": float(k[1]),
                "high": float(k[2]),
                "low": float(k[3]),
                "close": float(k[4]),
                "volume": float(k[5]),
                "close_time": k[6],
            })

        if len(data) < limit:
            break

        # Move start to after last candle
        current_start = data[-1][0] + 1

        if end_time and current_start > end_time:
            break

        # Rate limiting
        time.sleep(0.2)

    return all_klines


def date_to_ms(date_str: str) -> int:
    """Convert 'YYYY-MM-DD' to millisecond timestamp."""
    dt = datetime.strptime(date_str, "%Y-%m-%d")
    return int(dt.timestamp() * 1000)
