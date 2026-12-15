"""Live / paper trader. Run once per trading day, ~15 minutes before the close
(3:45 pm ET). It: checks safety limits -> gets prices -> asks the model ->
rebalances toward the target portfolio -> logs everything."""
import csv
import time
import uuid
from datetime import datetime
from pathlib import Path

import pandas as pd

from . import data as D
from . import model as M
from .broker import Alpaca
from .features import build_dataset
from .risk import Guard, RiskLimits, choose_targets, clamp_order

LOG = Path(__file__).resolve().parent.parent / "logs"


def log(msg):
    LOG.mkdir(exist_ok=True)
    line = f"{datetime.now():%Y-%m-%d %H:%M:%S}  {msg}"
    print(line)
    with open(LOG / "bot.log", "a") as f:
        f.write(line + "\n")


def record_trade(row: dict):
    f = LOG / "trades.csv"
    new = not f.exists()
    with open(f, "a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(row))
        if new:
            w.writeheader()
        w.writerow(row)


def run(cfg: dict, live: bool, dry_run: bool, force: bool = False):
    mc = cfg["model"]
    lim = RiskLimits(**cfg["risk"])
    br = Alpaca(live=live)
    tag = "LIVE 💵" if live else "PAPER"
    log(f"=== run start [{tag}{' dry-run' if dry_run else ''}] ===")

    clock = br.clock()
    if not clock["is_open"] and not force:
        log(f"Market closed (next open {clock['next_open']}). Nothing to do.")
        return

    acct = br.account()
    if acct.get("trading_blocked") or acct.get("account_blocked"):
        log("Account is blocked by Alpaca. Stopping."); return
    equity, last_eq = float(acct["equity"]), float(acct["last_equity"])
    bp = float(acct.get("non_marginable_buying_power") or acct["cash"])  # never use margin
    log(f"Equity ${equity:,.2f} (yesterday ${last_eq:,.2f}), cash-buying-power ${bp:,.2f}")

    ok, why = Guard(lim).check(equity, last_eq)
    if not ok:
        log(why); return

    # --- model: load, or retrain if stale ---
    bars = D.load(cfg["symbols"], mc["history_days"], use_cache=False)
    ds = build_dataset(bars, mc["horizon_days"])
    try:
        m = M.load()
        age = (pd.Timestamp.now() - pd.Timestamp(m.trained_at)).days
    except FileNotFoundError:
        m, age = None, 10**9
    if age > mc["retrain_every_days"] * 7 / 5:     # trading days -> calendar days
        log("Retraining model…")
        m = M.train(ds); m.trained_at = str(pd.Timestamp.now()); M.save(m)

    latest = ds.groupby("symbol").tail(1).set_index("symbol")
    probs = dict(zip(latest.index, M.predict(m, latest)))
    log("P(up): " + ", ".join(f"{s} {p:.2f}" for s, p in sorted(probs.items(), key=lambda x: -x[1])))

    pos = br.positions()
    for s, p in pos.items():
        if float(p["unrealized_plpc"]) <= -lim.stop_loss_pct:
            log(f"Stop-loss: {s} down {float(p['unrealized_plpc']):.1%}")
            probs[s] = 0.0
        elif s not in probs:
            probs[s] = 0.0   # something we don't manage anymore -> exit

    held = {s: float(p["market_value"]) for s, p in pos.items()}
    targets = choose_targets(probs, set(held), equity, lim, mc["buy_threshold"], mc["sell_threshold"])
    log("Targets: " + (", ".join(f"{s} ${v:,.0f}" for s, v in targets.items()) or "all cash"))

    if br.open_orders() and not dry_run:
        log("Cancelling stale open orders"); br.cancel_all()

    # Sells first (frees cash), then buys.
    orders = []
    for s in set(held) | set(targets):
        delta = targets.get(s, 0.0) - held.get(s, 0.0)
        if s in held and s not in targets:
            orders.append((s, "close", -held[s]))
        else:
            d = clamp_order(delta, lim)
            if d:
                orders.append((s, "sell" if d < 0 else "buy", d))
    orders.sort(key=lambda o: o[2])

    for s, side, val in orders:
        if side == "buy":
            val = min(val, bp - 1)
            if val < lim.min_order_value:
                log(f"Skip buy {s}: not enough buying power"); continue
        log(f"{'[dry] ' if dry_run else ''}{side.upper():5} {s:5} ${abs(val):,.2f}  (P(up)={probs.get(s, 0):.2f})")
        if dry_run:
            continue
        try:
            if side == "close":
                br.close_position(s)
            else:
                br.market_order(s, val, side, client_id=f"aibot-{uuid.uuid4().hex[:12]}")
            if side == "buy":
                bp -= val
            record_trade({"time": datetime.now().isoformat(timespec="seconds"), "mode": tag,
                          "symbol": s, "side": side, "notional": round(abs(val), 2),
                          "p_up": round(probs.get(s, 0), 4), "equity": round(equity, 2)})
        except Exception as e:
            log(f"ORDER FAILED {s}: {e}")
        time.sleep(0.3)
    log("=== run end ===")
