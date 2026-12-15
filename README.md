# AI ETF Trading Bot

A machine learning trading bot that trades U.S. sector and index ETFs through the Alpaca API. It runs automatically every weekday morning and has been paper trading (simulated money, live market data) since November 2026.

Built by **Charlie Homberger**, Finance & Entrepreneurship student at CU Boulder's Leeds School of Business.

## What it does

1. **Pulls market data** for a watchlist of ETFs from Alpaca.
2. **Engineers features** from price and volume history.
3. **Predicts** with an ML model whether each ETF is likely to rise over the next trading period.
4. **Sizes positions and manages risk** with position limits, stop-losses, and kill switches that halt trading if losses pass a set threshold.
5. **Places orders** through the Alpaca API, then logs every run.

It runs on a schedule: the first time my laptop is awake between 8 AM and 2 PM on a weekday, the bot runs once and skips days the market is closed.

## How I tested it

- **Walk-forward backtesting:** the model is trained only on past data and tested on the period that follows, so it never "sees the future."
- **Paper trading:** after backtesting, I ran it live with simulated money to see how it behaves in real market conditions.
- **Built to be real-money ready:** live trading stays locked until a separate confirmation setting is turned on.

## Results so far (paper trading)

| | |
|---|---|
| Period | Nov 17 – Dec 14, 2026 (~4 weeks) |
| Starting value | $100,000 |
| Ending value | $99,675 (**−0.3%**) |
| Best point | about +2.4% (late November) |
| Worst point | about −2.5% (mid-November) |
| SPY, same period | [fill in] |
| Current holdings | DIA, XLE, XLF |

Four weeks is far too short to judge a strategy. I'm continuing to run it and will update these numbers.

## What I learned

- A model that looks great in a backtest can still be flat or negative live. **Overfitting** (tuning until the backtest looks perfect) is the biggest trap.
- **Risk management matters more than prediction.** Position sizing and stop-losses decide how much a bad day hurts.
- Automating something to run reliably every day (scheduling, logging, handling closed markets) took as much work as the model.

## Next steps

- Compare results against a simple buy-and-hold SPY benchmark every month
- Test a 5-day prediction horizon, which is often less noisy than next-day
- Add features like VIX level, interest rates, and earnings dates

## Tech

Python · Alpaca API · machine learning · YAML config

---

# AI Trading Bot

A machine-learning stock/ETF trading bot for [Alpaca](https://alpaca.markets). It learns from about 6 years of daily price data, predicts each day which ETFs are likely to go up tomorrow, and rebalances the account toward them. Hard risk limits apply to every trade.

**Start with paper trading (fake money).** Real-money trading is built in, but it stays locked until you turn it on in three separate places.

---

## How it works

```
prices ──▶ 26 features ──▶ ML model ──▶ P(up) per ETF ──▶ risk manager ──▶ orders
           (momentum,       (gradient-     e.g. SPY 0.57       (position caps,
            volatility,      boosted        QQQ 0.55            stop-loss,
            RSI, MACD,       trees)         XLE 0.46            kill switches)
            vs. market…)
```

1. **Features** (`bot/features.py`): recent returns, distance from 10/20/50/200-day moving averages, volatility, RSI, MACD, volume spikes, and strength relative to SPY. Each day's features use only data available at that day's close.
2. **Model** (`bot/model.py`): a gradient-boosted decision-tree classifier from scikit-learn. It outputs a probability that each ETF closes higher tomorrow. The trees are kept small on purpose, because a model that is too flexible memorises noise.
3. **Decisions** (`bot/risk.py`): it buys when P(up) ≥ 0.55 and exits when P(up) < 0.48. Stronger conviction gets a bigger position, subject to the caps below.
4. **Backtest** (`bot/backtest.py`): a *walk-forward* test. The model is retrained every 20 days on past data only and then trades the days that follow, the same way it would run live. Trading costs are included.

### Risk limits (set them in `config.yaml`)

| Rule | Default |
|---|---|
| Max in any one ETF | 15% of the account |
| Max invested at once | 90% (at least 10% always in cash) |
| Max positions | 5 |
| Stop-loss per position | −5% |
| Daily loss limit | Account down 3% today → no more trades today |
| **Kill switch** | Account 15% below its peak → bot halts until you reset it manually |
| Max single order | $5,000 |
| Margin / shorting | Never. It only spends cash it actually has |

---

## Setup (about 15 minutes)

**1. Install Python 3.10+ and the libraries**
```bash
pip install -r requirements.txt
```

**2. Make a free Alpaca account** at alpaca.markets. In the dashboard, switch to **Paper Trading** and generate API keys.

**3. Add your keys.** Copy `.env.example` to `.env` and paste the keys in. Never share this file or upload it to GitHub (`.gitignore` already excludes it).

**4. Backtest it**
```bash
python main.py backtest
```
This prints Bot vs Buy & Hold results and saves a chart to `logs/backtest.png`.

**5. Train the model**
```bash
python main.py train
```
This prints an honest out-of-sample score (see "Reading the results" below).

**6. Do a dry run.** It shows what it *would* trade without placing any orders:
```bash
python main.py trade --dry-run            # during market hours
python main.py trade --dry-run --force    # any time, just to test
```

**7. Paper trade for real**
```bash
python main.py trade
python main.py status
```

### Run it automatically every trading day

It's built to run **once a day, around 3:45 pm Eastern** (1:45 pm Denver time). If the market is closed it does nothing, so it's safe to schedule every weekday.

- **Mac/Linux:** run `crontab -e` and add (adjust the path):
  `45 13 * * 1-5 cd /path/to/ai-trading-bot && /usr/bin/python3 main.py trade >> logs/cron.log 2>&1`
  (That assumes your computer is set to Mountain Time.)
- **Windows:** use Task Scheduler with a daily trigger at 1:45 pm on weekdays. Set the action to `python main.py trade` and "Start in" to the bot folder.

Your computer has to be on at that time. Later on you could move it to a cheap cloud server.

Everything is logged to `logs/bot.log` and `logs/trades.csv`.

---

## Going live with real money

Do this only after **at least 1–2 months of paper trading** where the results look sensible. Then:

1. In Alpaca, fund a live account and generate **live** API keys. They're different from the paper keys.
2. Add them to `.env` as `ALPACA_LIVE_API_KEY` / `ALPACA_LIVE_SECRET_KEY`, and add `ALPACA_LIVE_CONFIRM=I_UNDERSTAND`.
3. Set `mode: live` in `config.yaml`.
4. Run `python main.py trade --live`.

If any of the three (config, env var, `--live` flag) is missing, it refuses and tells you which one. Paper keys can't trade real money, and live keys aren't used unless all three are set.

**Start small.** Lower `max_order_value` to fit the amount you're putting in. Also note that US rules treat accounts under $25k that make 4+ round-trip day trades in 5 days as "pattern day traders". This bot holds overnight, so it normally isn't affected, but be aware of the rule.

If the kill switch trips, read `logs/bot.log`, figure out what happened, then delete `logs/risk_state.json` to re-enable trading.

---

## Reading the results (please read this)

- **AUC** in `train` measures how well the model ranks up days vs down days. 0.50 is a coin flip. On daily stock data, **0.52–0.55 is realistic and already decent**. If you ever see 0.70+, something is almost certainly leaking future data. Be suspicious, not excited.
- **Beating buy-and-hold is hard.** In a strong bull market, a bot that sits partly in cash will usually lag. The bot's real advantage is *risk control*: smaller drawdowns, and getting out during downturns. Compare **Sharpe ratio** and **max drawdown**, not just total return.
- **Backtests flatter.** Real fills, delays and regime changes are worse than any simulation. Paper trading is the real test.
- Run `python main.py backtest --synthetic` to check that the code works without internet or API keys. Those prices are random, so the numbers mean nothing.

## Ideas to improve it

- Try `horizon_days: 5` (predict a week out). It's often less noisy than next-day.
- Add or remove ETFs in `symbols`.
- Add features: VIX level, interest rates, earnings dates.
- Tune `buy_threshold` up for fewer, higher-conviction trades.
- Whatever you change, **re-run the backtest every time**, and be careful not to tune until the backtest looks perfect. That's overfitting.

## Files

```
main.py            command line
config.yaml        all settings & risk limits
bot/data.py        price data (Alpaca) + synthetic test data
bot/features.py    feature engineering
bot/model.py       ML model
bot/backtest.py    walk-forward backtester + chart
bot/risk.py        position sizing, stop-loss, kill switches
bot/broker.py      Alpaca order API
bot/live.py        the daily trading routine
```

---

*This is an educational project, not financial advice. Trading can lose money, including more than you expect, quickly. Only trade money you can afford to lose.*
