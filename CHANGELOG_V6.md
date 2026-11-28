# V6.0 changes

- Rebuilt the backtest as a futures-style Long/Short simulator with configurable leverage and initial-margin cap.
- Added fee- and slippage-aware position sizing, per-side execution costs, user-assumed funding charges, and a simplified isolated-margin liquidation estimate.
- Added gap-aware stop/target fills; intrabar stop is prioritized over target and estimated liquidation is handled separately.
- Strengthened 1H construction: only four contiguous, aligned 15m candles are accepted as a complete hour.
- Uses the same 15m source for 1H aggregation in live scanning to avoid mismatched timestamps.
- Added chronological Train 60% / Validation 20% / OOS 20% evaluation with separate capital resets.
- Scanner prefers OKX USDT swap instruments and clearly labels Spot fallback as price-data-only.
- Kept the system simulation-only: no private API credentials or real order execution.

## Known limitations
- Liquidation uses a simplified approximation, not OKX's full maintenance-margin tiers or risk engine.
- Funding is configured by the user, not fetched as historical instrument-specific funding data.
- Paper Trading remains session-based and manual-close; it is not an always-on bot.
