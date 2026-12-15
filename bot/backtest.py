"""Walk-forward backtest: the model is only ever trained on data from BEFORE the
day it's trading, then periodically refit — the same way it would run live."""
import numpy as np
import pandas as pd

from . import model as M
from .features import build_dataset
from .risk import RiskLimits, choose_targets, clamp_order


def run(bars: dict[str, pd.DataFrame], cfg: dict, verbose=True) -> dict:
    mc, bc = cfg["model"], cfg["backtest"]
    lim = RiskLimits(**cfg["risk"])
    h = mc["horizon_days"]
    ds = build_dataset(bars, h)
    closes = pd.DataFrame({s: b["close"] for s, b in bars.items()}).sort_index()
    next_ret = closes.pct_change().shift(-1)            # return from today's close to tomorrow's
    dates = closes.index
    cost = bc["cost_bps"] / 1e4

    cash, equity = float(bc["starting_cash"]), float(bc["starting_cash"])
    pos = {}            # symbol -> dollar value held
    entry = {}          # symbol -> entry price
    peak, halted, skip_today = equity, False, False
    m, last_fit = None, -10**9
    log = []

    for i, d in enumerate(dates[:-1]):
        if i < mc["min_train_days"]:
            continue
        # --- (re)train on rows whose outcome was known before today ---
        if i - last_fit >= mc["retrain_every_days"]:
            cutoff = dates[i - h]
            m = M.train(ds.loc[:cutoff])
            last_fit = i
        today = ds.loc[[d]] if d in ds.index else None
        trades = 0.0

        if not halted and not skip_today and today is not None and len(today):
            rows = today.set_index("symbol")
            probs = dict(zip(rows.index, M.predict(m, rows)))
            # stop-loss: force exit
            for s in list(pos):
                if entry.get(s) and closes.at[d, s] / entry[s] - 1 <= -lim.stop_loss_pct:
                    probs[s] = 0.0
            targets = choose_targets(probs, set(pos), equity, lim,
                                     mc["buy_threshold"], mc["sell_threshold"])
            for s in set(pos) | set(targets):
                delta = clamp_order(targets.get(s, 0.0) - pos.get(s, 0.0), lim)
                if s not in targets and s in pos:           # full exit ignores the size cap
                    delta = -pos[s]
                if delta == 0:
                    continue
                if s not in pos or pos[s] == 0:
                    entry[s] = closes.at[d, s]
                pos[s] = pos.get(s, 0.0) + delta
                cash -= delta + abs(delta) * cost
                trades += abs(delta)
                if pos[s] <= 1e-9:
                    pos.pop(s); entry.pop(s, None)
        skip_today = False

        # --- mark to market at tomorrow's close ---
        prev_eq = equity
        for s in pos:
            r = next_ret.at[d, s]
            pos[s] *= 1 + (0 if np.isnan(r) else r)
        equity = cash + sum(pos.values())
        day_ret = equity / prev_eq - 1
        peak = max(peak, equity)
        if day_ret <= -lim.daily_loss_limit_pct:
            skip_today = True
        if 1 - equity / peak >= lim.max_drawdown_kill_pct and not halted:
            halted = True
            if verbose:
                print(f"  ! kill switch tripped on {dates[i+1].date()} (drawdown ≥ {lim.max_drawdown_kill_pct:.0%})")
            # liquidate
            for s in list(pos):
                cash += pos[s] - abs(pos[s]) * cost
                pos.pop(s)
            entry.clear()
            equity = cash
        log.append({"date": dates[i + 1], "equity": equity, "exposure": sum(pos.values()) / equity,
                    "n_pos": len(pos), "turnover": trades / prev_eq})

    eq = pd.DataFrame(log).set_index("date")
    # Benchmark: equal-weight buy & hold of the same symbols over the same period
    bh = (1 + closes.pct_change().loc[eq.index].mean(axis=1).fillna(0)).cumprod() * bc["starting_cash"]
    res = {"equity": eq, "benchmark": bh,
           "stats": stats(eq["equity"]), "bench_stats": stats(bh),
           "avg_exposure": eq["exposure"].mean(), "avg_daily_turnover": eq["turnover"].mean()}
    return res


def stats(eq: pd.Series) -> dict:
    r = eq.pct_change().dropna()
    yrs = max(len(r) / 252, 1e-9)
    dd = (eq / eq.cummax() - 1).min()
    return {"total_return": eq.iloc[-1] / eq.iloc[0] - 1,
            "cagr": (eq.iloc[-1] / eq.iloc[0]) ** (1 / yrs) - 1,
            "sharpe": r.mean() / r.std() * np.sqrt(252) if r.std() > 0 else 0.0,
            "max_drawdown": dd,
            "pct_days_up": (r > 0).mean()}


def report(res: dict) -> str:
    s, b = res["stats"], res["bench_stats"]
    rows = [("Total return", "total_return", "{:+.1%}"), ("CAGR", "cagr", "{:+.1%}"),
            ("Sharpe ratio", "sharpe", "{:.2f}"), ("Max drawdown", "max_drawdown", "{:.1%}"),
            ("% days up", "pct_days_up", "{:.1%}")]
    out = [f"{'':16}{'Bot':>12}{'Buy & hold':>14}"]
    for name, k, fmt in rows:
        out.append(f"{name:16}{fmt.format(s[k]):>12}{fmt.format(b[k]):>14}")
    out.append(f"\nAvg invested: {res['avg_exposure']:.0%} of equity | "
               f"avg daily turnover: {res['avg_daily_turnover']:.1%}")
    eq = res["equity"]
    out.append(f"Period: {eq.index[0].date()} → {eq.index[-1].date()} ({len(eq)} trading days)")
    return "\n".join(out)


def plot(res: dict, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(10, 6), sharex=True,
                                 gridspec_kw={"height_ratios": [3, 1]})
    a1.plot(res["equity"]["equity"], label="AI bot", lw=1.6)
    a1.plot(res["benchmark"], label="Buy & hold (equal weight)", lw=1.2, alpha=.7)
    a1.set_ylabel("Account value ($)"); a1.legend(); a1.grid(alpha=.3)
    a1.set_title("Walk-forward backtest")
    a2.fill_between(res["equity"].index, res["equity"]["exposure"], alpha=.5)
    a2.set_ylabel("% invested"); a2.set_ylim(0, 1); a2.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(path, dpi=120); plt.close(fig)
