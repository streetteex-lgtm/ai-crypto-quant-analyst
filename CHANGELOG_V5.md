# V5 changelog

## What changed from V4
- Fixed backtest sequencing: an intrabar exit cannot be followed by a new entry at the same candle's open.
- Added fresh-signal entry gating to prevent repeated entries while a LONG/SHORT signal remains continuously active.
- Added a four-candle cooldown after an exit.
- Excluded the final incomplete 1H candle when aggregating 15m CSV data.
- Prevented a training-segment signal from triggering an entry at the first OOS candle when OOS starts with a fresh simulated account.
- Kept the Balanced Strategy B indicator/rule set; V5 is primarily an execution/backtest integrity correction, not a claim of higher profitability.

## Validation
- Python syntax compilation passed.
- The included synthetic sample was used for a smoke test only. On that sample, V4 logic produced 45 trades and V5 logic produced 39 trades; both remained negative. This is not market-performance evidence and does not validate the strategy.
- Re-run tests on each coin with sufficient real OHLCV history. Evaluate OOS and walk-forward results before drawing conclusions.

## Safety
Educational simulation only. No private OKX credentials or live order execution are included.
