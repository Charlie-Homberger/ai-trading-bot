#!/usr/bin/env python3
"""AI Trading Bot — command line.

  python main.py backtest                 # test the strategy on history
  python main.py backtest --synthetic     # test the code offline with fake prices
  python main.py train                    # train + save the model
  python main.py trade --dry-run          # show what it WOULD trade (paper account)
  python main.py trade                    # place paper trades
  python main.py trade --live             # REAL money (see README — needs 3 confirmations)
  python main.py status                   # account, positions, safety state
"""
import argparse
import os
import sys
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent


def load_env():
    """Tiny .env loader so you don't need python-dotenv."""
    f = ROOT / ".env"
    if f.exists():
        for line in f.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def live_allowed(cfg, flag: bool) -> bool:
    """Real money only if config, flag AND env var all agree. Any one alone = refuse."""
    wants = cfg.get("mode") == "live" or flag
    if not wants:
        return False
    checks = {"config.yaml has  mode: live": cfg.get("mode") == "live",
              "command has  --live": flag,
              "env has  ALPACA_LIVE_CONFIRM=I_UNDERSTAND": os.getenv("ALPACA_LIVE_CONFIRM") == "I_UNDERSTAND"}
    missing = [k for k, v in checks.items() if not v]
    if missing:
        print("Refusing to trade real money. Missing:\n  - " + "\n  - ".join(missing))
        sys.exit(2)
    return True


def main():
    load_env()
    ap = argparse.ArgumentParser(description="AI trading bot")
    ap.add_argument("cmd", choices=["backtest", "train", "trade", "status"])
    ap.add_argument("--synthetic", action="store_true", help="use fake random-walk prices (offline test)")
    ap.add_argument("--dry-run", action="store_true", help="decide trades but don't send orders")
    ap.add_argument("--live", action="store_true", help="real money (needs config + env confirmation)")
    ap.add_argument("--force", action="store_true", help="run even if market is closed (use with --dry-run)")
    ap.add_argument("--config", default=str(ROOT / "config.yaml"))
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))

    from bot import data as D, model as M
    from bot.features import build_dataset

    if a.cmd == "backtest":
        from bot import backtest as B
        print(f"Loading {len(cfg['symbols'])} symbols{' (SYNTHETIC)' if a.synthetic else ''}…")
        bars = D.load(cfg["symbols"], cfg["model"]["history_days"], synthetic=a.synthetic)
        print("Running walk-forward backtest (model retrained every "
              f"{cfg['model']['retrain_every_days']} days)…")
        res = B.run(bars, cfg)
        print("\n" + B.report(res))
        out = ROOT / "logs"; out.mkdir(exist_ok=True)
        B.plot(res, out / "backtest.png")
        res["equity"].to_csv(out / "backtest_equity.csv")
        print(f"\nChart: {out/'backtest.png'}")
        if a.synthetic:
            print("NOTE: synthetic prices are random — these numbers say nothing about real markets.")

    elif a.cmd == "train":
        bars = D.load(cfg["symbols"], cfg["model"]["history_days"], synthetic=a.synthetic)
        ds = build_dataset(bars, cfg["model"]["horizon_days"])
        split = ds.index.unique()[int(len(ds.index.unique()) * 0.8)]
        m = M.train(ds.loc[:split])
        print("Out-of-sample check (last 20% of history, never seen in training):")
        for k, v in M.evaluate(m, ds.loc[split:].iloc[1:]).items():
            print(f"  {k:14} {v:.3f}" if isinstance(v, float) else f"  {k:14} {v}")
        print("  (AUC 0.50 = coin flip. Anything above ~0.53 on daily stock data is notable.)")
        m = M.train(ds); m.trained_at = str(pd.Timestamp.now()); M.save(m)
        print(f"Final model trained on all data and saved to {M.MODEL_PATH}")

    elif a.cmd == "trade":
        from bot import live as L
        L.run(cfg, live=live_allowed(cfg, a.live), dry_run=a.dry_run, force=a.force)

    elif a.cmd == "status":
        from bot.broker import Alpaca
        from bot.risk import STATE
        br = Alpaca(live=live_allowed(cfg, a.live))
        ac = br.account()
        print(f"{'LIVE' if br.live else 'PAPER'} account  equity ${float(ac['equity']):,.2f}  cash ${float(ac['cash']):,.2f}")
        for s, p in br.positions().items():
            print(f"  {s:6} ${float(p['market_value']):>10,.2f}  P/L {float(p['unrealized_plpc']):+.2%}")
        if STATE.exists():
            print("Safety state:", STATE.read_text())


if __name__ == "__main__":
    main()
