# V7.0 changes — Adaptive Balanced

- Added ATR%-based rolling volatility regimes using prior bars only to avoid current/future threshold leakage.
- Requires 6/6 confirmations in HIGH volatility; uses 5/6 in LOW/NORMAL; blocks new entries in EXTREME volatility.
- Explicitly blocks RANGE and MIXED market regimes; only confirmed 1H uptrend/downtrend regimes can signal.
- Added multi-coin Backtest selection for BTC, ETH, PI and HYPE with independent Train 60% / Validation 20% / OOS 20% splits and capital resets.
- Added separate Long and Short performance statistics.
- Improved Paper Trading update to process every newly available completed candle since the last check, rather than checking only the latest candle.
- Added multi-position paper simulation, manual close and CSV export; no private API or real order execution.
- Set default simulated leverage to 1x while retaining an adjustable educational simulation control.

## Known limitations
- Multi-coin results are independent per-coin simulations, not a combined shared-capital portfolio.
- Paper Trading requires a user-triggered refresh and Streamlit session state may reset.
- Liquidation remains a simplified isolated-margin estimate; funding remains user-assumed rather than historical.
- Software smoke tests on synthetic data do not establish profitability or live-market performance.
