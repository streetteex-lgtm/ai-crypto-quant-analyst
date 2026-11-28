# AI Crypto Quant Analyst V7 — Adaptive Balanced

Educational **simulation only**. V7 uses public OKX market data and does not connect to private accounts, wallets, or real order endpoints.

## V7 features
- BTC, ETH, PI and HYPE scanner using OKX public OHLCV; prefers USDT swap symbols and labels Spot fallback as price-data-only.
- 15m execution signals with completed 1H EMA50/EMA200 trend confirmation.
- Adaptive volatility filter using ATR% rolling quantiles computed from prior candles only:
  - LOW / NORMAL: minimum score 5/6.
  - HIGH: minimum score 6/6.
  - EXTREME: no new entries.
- Only UPTREND and DOWNTREND regimes are eligible; RANGE / MIXED are filtered.
- Backtest supports one or multiple selected coins, each evaluated independently with Train 60% / Validation 20% / OOS 20% chronological splits and separate capital resets.
- Long and Short statistics are reported separately.
- Futures-style simulation includes fees, slippage, configurable leverage, margin cap, ATR stop, R/R target, assumed funding and a simplified isolated-margin liquidation estimate.
- Paper Trading supports multiple simulated positions, manual close, and user-triggered OHLC-based SL/TP checks across every completed candle since the last check.
- CSV export for Backtest and Paper Trading logs.

## Run locally

```bash
python -m pip install -r requirements.txt
streamlit run app.py
```

## Deploy on Streamlit Community Cloud
1. Upload all files in this folder to a GitHub repository.
2. Create a Streamlit app from that repository.
3. Select `app.py` as the main file.

## CSV format
Backtest accepts 15-minute OHLCV CSV with columns:

`timestamp, open, high, low, close, volume`

Timestamps should be candle opening times and UTC or timezone-aware. The app builds 1H bars only from exactly four contiguous, aligned 15m candles.

## Important limitations
- Rule-based educational simulator; it is not a trained ML model and does not guarantee positive returns, a particular win rate, or profit factor.
- Multi-coin Backtests are independent simulations with separate starting capital, not a shared-capital portfolio test.
- Paper Trading only checks prices when the user clicks the update button; it is not an always-on service and does not run in the background.
- Streamlit session state may reset when a cloud session restarts. Export the CSV log to preserve records.
- Liquidation is a simplified estimate, not OKX's instrument-specific risk engine.
- Funding is a user-entered assumption, not historical OKX funding data.
- If Spot OHLCV is used as fallback, it is only a price proxy and does not make Spot markets shortable.
- No API keys, private endpoints, wallet access, or real orders are used.

## Validation note
The V7 Python file was syntax-compiled and its signal/backtest functions were exercised on a synthetic OHLCV dataset. This is a software smoke test only, not evidence of live-market profitability. Run fresh historical OKX Backtests for each coin and inspect OOS and directional results before drawing conclusions.
