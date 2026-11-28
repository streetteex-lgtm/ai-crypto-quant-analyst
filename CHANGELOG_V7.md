# V7.0

## Diagnosis of V6 (from the reported backtest, 15m, 90 days)
- Train: win rate 27.7%, PF 0.48, 101 trades. Validation: 26.8%, PF 0.55. With a 2R target the break-even win rate is 33.3%
  before costs, so the entry signal had no edge in two of three segments; the OOS segment (52% win rate, PF 1.56, 44 trades)
  looks like a regime effect rather than skill (the win rate swung by ~25 points between segments).
- Round-trip cost = 2×(0.05% fee + 0.03% slippage) = 0.16%. A 15m 1.5×ATR stop is a fraction of a percent of price, so costs
  consumed a large share of each trade's risk. ATR grows roughly with √time, so a 4H bar has ~4× the 15m range and a 3×ATR
  stop is 2× wider than 1.5×ATR: cost as a fraction of risk falls roughly 8× (an approximation, not a measured number).
- 90 days of data cannot separate skill from one market regime.

## Changes
- New `strategy.py` engine (pure pandas/numpy): Donchian breakout + EMA regime filter, ATR chandelier trailing stop, no fixed TP.
- 4H / 1D timeframes; 1H data from OKX (up to 3 years) or any CSV ≤ strategy timeframe, aggregated only from complete buckets.
- Funding default 1 bp / 8h (V6: 0). Same-bar stop-out after entry is simulated. Gap-through-stop fills at the worse open.
- Entry guards: cost filter (stop ≥ 8× round-trip cost) and liquidation guard (stop inside 80% of liquidation distance).
- Reports: full-period vs buy & hold, cost stress ×0/1/2/3, parameter plateau, rolling walk-forward with chained capital, SQN / Avg R.
- Paper Trading shows a live trailing-stop level instead of a fixed target.
- `backtest_cli.py` and `test_engine.py` (16 tests).

## Evidence used
- Rozario et al., *A Decade of Evidence of Trend Following Investing in Cryptocurrencies* — MA trend rules profitable at daily scale;
  intraday not; parameters unstable, so avoid trusting in-sample optima. https://arxiv.org/abs/2009.12155
- *Systematic Trend-Following with Adaptive Portfolio Construction* (arXiv 2602.11708) — 6H bars, ATR trailing stop ≈2.5×,
  Sharpe falls from 2.87 at 0 bps to 1.62 at 12 bps cost; self-reported, unverified, one calibration period. https://arxiv.org/html/2602.11708v1
- *EMA crossover on intraday BTC with walk-forward* (arXiv 2602.10785) — break-even cost ≈0.4%/trade; high-frequency data far
  more cost sensitive; out-of-sample ≈ buy & hold with lower drawdown. https://arxiv.org/html/2602.10785v1

## Not verified
- No real market data was available in the build environment (no network). Engine mechanics are unit-tested; profitability on real
  OKX data has NOT been measured. Run the app / CLI on 2–3 years of real data.
- The OKX 1H download loop (pagination) could not be run here.
