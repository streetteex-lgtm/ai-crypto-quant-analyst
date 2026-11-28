# AI Crypto Quant Analyst V6 — Adaptive Balanced

Educational **futures-style simulation only**. The app uses public OKX OHLCV data and never sends orders or connects to a private account.

## Features
- BTC, ETH, PI and HYPE market scanner using OKX public candles.
- Prefers OKX USDT swap symbols where available; Spot OHLCV is a fallback price-data source only.
- 15m execution signals with completed 1H EMA50/EMA200 trend confirmation.
- Balanced rule-based scoring (at least 5/6 confirmations), RSI, MACD, ADX, EMA and volume filters.
- Futures-style Long/Short backtest with configurable leverage, isolated-margin cap, fees, slippage and user-assumed funding rate.
- Conservative execution assumptions: next-bar open entries, gap-aware exits, stop-first intrabar tie-break, one position at a time, cooldown after exits.
- Chronological Train 60% / Validation 20% / OOS 20% reporting with separate capital resets.
- Paper Trading simulation only; no real order execution.

## Run locally

```bash
python -m pip install -r requirements.txt
streamlit run app.py
```

## Deploy on Streamlit Community Cloud
1. Upload the files in this repository to GitHub.
2. Create a Streamlit app from the repository and select `app.py` as the main file.
3. Streamlit Cloud installs dependencies from `requirements.txt`.

## CSV format
The Backtest tab accepts 15-minute OHLCV CSV with these columns:

`timestamp, open, high, low, close, volume`

Timestamps should represent the **opening time** of each 15m candle and be UTC or timezone-aware. The app only builds 1H bars from exactly four contiguous, aligned 15m candles.

## Important modeling limitations
- This is a deterministic rule-based strategy, not a trained machine-learning model. It does not guarantee positive returns or a particular win rate/profit factor.
- The liquidation price is a simplified isolated-margin estimate, not OKX's instrument-specific risk engine or liquidation engine.
- Funding is a user-configured assumption in basis points per 8 hours. It is **not** downloaded historical funding data, and actual OKX funding intervals/rates may differ.
- If the scanner falls back to Spot OHLCV, those candles are only used as a price-data proxy. Spot markets do not thereby support short selling.
- Paper Trading is session-based and manually closed. It does not monitor prices or close positions in the background; download the log if you need a durable record.
- No API keys, private endpoints, wallet access, or real orders are used.

## Risk note
Leverage magnifies losses as well as gains. Treat all results as educational research. Do not use this project to place real trades or risk money based on simulated performance.
