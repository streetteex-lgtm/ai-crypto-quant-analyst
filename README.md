# AI Crypto Quant Analyst V7 — Trend Following

Educational **futures-style simulation only**. Uses public OKX OHLCV; never sends orders or touches an account.

## What changed vs V6 (short version)
V6 traded 15m with a 1.5×ATR(15m) stop and a fixed 2R target. At 0.16% round-trip cost the stop was so tight that
costs ate a large share of every trade's risk, and the win rate (≈27% in your Train/Validation runs) was already below
the 33% break-even of a 2R target *before* costs. V7 moves to 4H/1D trend following, which is what the published
crypto evidence supports (see `CHANGELOG_V7.md`).

- **Entry:** close breaks the prior N-bar Donchian high (long) / low (short), only in the direction of the EMA regime.
- **Exit:** no fixed take-profit. ATR chandelier trailing stop + Donchian exit channel, ratcheting only in your favour.
- **Size:** fixed % of equity risked to the stop (volatility-scaled), costs included, margin cap, liquidation guard.
- **Validation:** cost stress test, parameter-plateau scan, rolling walk-forward (pick params on the past, trade the next 90 days).

## Run
```bash
python -m pip install -r requirements.txt
streamlit run app.py                       # UI
python backtest_cli.py --csv your_1h.csv --tf 4h   # same research report in the terminal
python -m pytest -q test_engine.py         # engine tests (no look-ahead, accounting, gap fills, ...)
```

## Data
- App: pick a coin → "โหลด" downloads up to 3 years of 1H candles from OKX and builds complete 4H/1D bars.
- CSV: `timestamp, open, high, low, close, volume`, any timeframe ≤ the strategy timeframe, timestamp = bar **open** time (UTC).
- `sample_synthetic_1h.csv` is **randomly generated** for smoke tests only. Results on it mean nothing about real markets.
- Use **2–3 years minimum** so the test covers bull, bear and sideways phases. 90 days is one regime and proves nothing.

## Honest expectations
- Trend following typically wins 30–45% of trades and earns through a few large winners; long flat/negative stretches are normal.
- Nothing here guarantees profit. Judge the system by: positive result at 2× costs, a broad plateau (not one lucky parameter set),
  and positive stitched walk-forward results across several coins and years — before any real-money use.
- Funding, liquidation and fills are simplified models. No API keys, no real orders.
