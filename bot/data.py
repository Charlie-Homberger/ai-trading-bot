"""Price data: Alpaca market-data API (free with any Alpaca account), cached to CSV.
Also a synthetic generator so everything can be tested offline."""
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import requests

DATA_URL = "https://data.alpaca.markets/v2/stocks/bars"
CACHE = Path(__file__).resolve().parent.parent / "data_cache"


def _headers():
    # Market data works with either your paper or live keys.
    key = os.getenv("ALPACA_API_KEY") or os.getenv("ALPACA_LIVE_API_KEY")
    secret = os.getenv("ALPACA_SECRET_KEY") or os.getenv("ALPACA_LIVE_SECRET_KEY")
    if not key or not secret:
        raise RuntimeError("Set ALPACA_API_KEY and ALPACA_SECRET_KEY (see README).")
    return {"APCA-API-KEY-ID": key, "APCA-API-SECRET-KEY": secret}


def fetch_bars(symbol: str, days: int) -> pd.DataFrame:
    """Daily OHLCV bars for one symbol, split/dividend adjusted."""
    end = datetime.now(timezone.utc) - timedelta(minutes=20)  # free plan: 15-min delay
    start = end - timedelta(days=int(days * 1.5) + 10)        # calendar vs trading days
    params = {"symbols": symbol, "timeframe": "1Day", "adjustment": "all",
              "start": start.isoformat(), "end": end.isoformat(),
              "limit": 10000, "feed": "iex"}
    rows, token = [], None
    while True:
        if token:
            params["page_token"] = token
        r = requests.get(DATA_URL, headers=_headers(), params=params, timeout=30)
        r.raise_for_status()
        j = r.json()
        rows += j.get("bars", {}).get(symbol, [])
        token = j.get("next_page_token")
        if not token:
            break
    if not rows:
        raise RuntimeError(f"No data returned for {symbol}")
    df = pd.DataFrame(rows).rename(columns={"t": "date", "o": "open", "h": "high",
                                            "l": "low", "c": "close", "v": "volume"})
    df["date"] = pd.to_datetime(df["date"]).dt.tz_localize(None).dt.normalize()
    return df.set_index("date")[["open", "high", "low", "close", "volume"]].tail(days)


def load(symbols, days, synthetic=False, use_cache=True) -> dict[str, pd.DataFrame]:
    if synthetic:
        return {s: synthetic_bars(s, days) for s in symbols}
    CACHE.mkdir(exist_ok=True)
    out = {}
    for s in symbols:
        f = CACHE / f"{s}.csv"
        fresh = f.exists() and (datetime.now().timestamp() - f.stat().st_mtime) < 6 * 3600
        if use_cache and fresh:
            out[s] = pd.read_csv(f, index_col=0, parse_dates=True)
        else:
            out[s] = fetch_bars(s, days)
            out[s].to_csv(f)
    return out


def synthetic_bars(symbol: str, days: int) -> pd.DataFrame:
    """Random-walk prices with regime changes. For testing the plumbing only —
    a model that 'wins' here has learned nothing about real markets."""
    rng = np.random.default_rng(abs(hash(symbol)) % 2**32)
    dates = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=days)
    regime = np.repeat(rng.normal(0.0003, 0.0008, days // 60 + 1), 60)[:days]
    rets = regime + rng.normal(0, 0.012, days)
    close = 100 * np.exp(np.cumsum(rets))
    openp = close * (1 + rng.normal(0, 0.003, days))
    high = np.maximum(openp, close) * (1 + abs(rng.normal(0, 0.004, days)))
    low = np.minimum(openp, close) * (1 - abs(rng.normal(0, 0.004, days)))
    vol = rng.integers(1_000_000, 5_000_000, days)
    return pd.DataFrame({"open": openp, "high": high, "low": low, "close": close,
                         "volume": vol}, index=dates)
