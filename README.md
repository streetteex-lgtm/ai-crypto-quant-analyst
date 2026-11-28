# AI Crypto Quant Analyst V5

Educational crypto research dashboard using OKX public OHLCV data. It supports BTC, ETH, PI and HYPE where an active OKX market pair is available.

## Features
- OKX public market data through CCXT (no API key/private API required)
- 15m execution signals with completed 1H trend confirmation
- Balanced Strategy B using EMA20/50/200, RSI14, MACD, ATR14, ADX14 and volume
- Regime filter: UPTREND / DOWNTREND / RANGE / MIXED
- Paginated historical OHLCV download for selectable 30/60/90/180-day windows
- Backtest with fee, slippage, risk sizing, exposure cap, SL/TP, equity curve
- Chronological Train 70% and OOS 30% backtests run independently
- Paper Trading opened from the latest signal; manual simulated close and CSV export
- No exchange order execution and no private API credentials

## Deploy on Streamlit Community Cloud
1. Upload `app.py`, `requirements.txt`, `README.md`, `.gitignore` and `sample_synthetic_data.csv` to the repository root.
2. In Streamlit Community Cloud choose the repository, branch `main`, and main file `app.py`.
3. Python 3.11 or 3.12 is recommended.

## Run locally
```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

## Backtest CSV format
A 15-minute OHLCV CSV with columns:
`timestamp,open,high,low,close,volume`

Timestamps should be ISO-8601 or pandas-readable. The app sorts timestamps and removes duplicate/invalid rows.

## Backtest assumptions
- A signal is generated only from completed candles.
- Entry occurs at the next 15m candle open.
- Only completed 1H candles are used for trend confirmation.
- Stop Loss = 1.5 ATR; Take Profit = configured Risk/Reward.
- If stop and target are both touched within one candle, the stop is assumed to occur first.
- Fee and slippage are applied to entry and exit.
- Train (first 70%) and OOS (last 30%) are tested separately, each with a fresh simulated starting balance.

## Important limitations
- The strategy is deterministic rule-based scoring, not a trained machine-learning model.
- OKX public endpoints can be rate-limited and market availability can differ by region/instrument.
- PI or HYPE may not have an active OKX spot pair. The app checks the available markets and reports an error rather than fabricating data.
- Paper Trading is session-based and is not monitored or executed in the background. Download the log to preserve it.
- This is educational software, not investment advice. No win rate or profit is guaranteed.


## V5 execution corrections
- Backtest entries require a fresh signal transition; persistent signals do not trigger repeated entries.
- A trade that exits within a candle cannot be re-opened on that same candle.
- A four-candle cooldown is applied after exits.
- The final incomplete 1H candle aggregated from 15m CSV data is excluded.
- These are execution-model corrections, not evidence of profitability. Re-test each coin and retain out-of-sample validation.
