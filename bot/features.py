"""Turns raw prices into the inputs the ML model learns from.
Every feature uses only data available at that day's close — no peeking ahead."""
import numpy as np
import pandas as pd


def _rsi(close: pd.Series, n: int = 14) -> pd.Series:
    d = close.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn.replace(0, np.nan))


def make_features(df: pd.DataFrame) -> pd.DataFrame:
    c, v = df["close"], df["volume"]
    r = np.log(c).diff()
    f = pd.DataFrame(index=df.index)
    for n in (1, 2, 5, 10, 20, 60):
        f[f"ret_{n}"] = c.pct_change(n)                        # momentum
    for n in (10, 20, 50, 200):
        f[f"ma_gap_{n}"] = c / c.rolling(n).mean() - 1          # distance from moving avg
    f["vol_10"] = r.rolling(10).std()                           # volatility
    f["vol_30"] = r.rolling(30).std()
    f["vol_ratio"] = f["vol_10"] / f["vol_30"]
    f["rsi_14"] = _rsi(c) / 100
    ema12, ema26 = c.ewm(span=12).mean(), c.ewm(span=26).mean()
    macd = ema12 - ema26
    f["macd_hist"] = (macd - macd.ewm(span=9).mean()) / c
    hi, lo = df["high"].rolling(20).max(), df["low"].rolling(20).min()
    f["range_pos_20"] = (c - lo) / (hi - lo)                    # where in 20-day range
    f["hl_spread"] = (df["high"] - df["low"]) / c
    f["gap"] = df["open"] / c.shift(1) - 1
    f["volume_z"] = (v - v.rolling(20).mean()) / v.rolling(20).std()
    f["dow"] = df.index.dayofweek
    return f


def make_target(df: pd.DataFrame, horizon: int) -> pd.Series:
    """1 if the close `horizon` days later is higher than today's close."""
    fut = df["close"].shift(-horizon) / df["close"] - 1
    return (fut > 0).astype(float).where(fut.notna())


def build_dataset(bars: dict[str, pd.DataFrame], horizon: int) -> pd.DataFrame:
    """Stacks all symbols into one long table so the model learns shared patterns.
    Adds market-wide context from SPY if present."""
    mkt = None
    if "SPY" in bars:
        m = bars["SPY"]["close"]
        mkt = pd.DataFrame({"mkt_ret_5": m.pct_change(5), "mkt_ret_20": m.pct_change(20),
                            "mkt_ma_gap_50": m / m.rolling(50).mean() - 1})
    frames = []
    for sym, df in bars.items():
        f = make_features(df)
        if mkt is not None:
            f = f.join(mkt, how="left")
            f["rel_strength_20"] = f["ret_20"] - f["mkt_ret_20"]
        f["target"] = make_target(df, horizon)
        f["fwd_ret"] = df["close"].shift(-horizon) / df["close"] - 1
        f["symbol"] = sym
        frames.append(f)
    out = pd.concat(frames).replace([np.inf, -np.inf], np.nan)
    return out.sort_index()


FEATURE_EXCLUDE = {"target", "fwd_ret", "symbol"}


def feature_cols(ds: pd.DataFrame) -> list[str]:
    return [c for c in ds.columns if c not in FEATURE_EXCLUDE]
