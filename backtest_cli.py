"""Command-line research report on your own OHLCV CSV.

    python backtest_cli.py --csv btc_1h.csv --tf 4h

CSV columns: timestamp, open, high, low, close, volume (any timeframe <= the chosen --tf; timestamps = bar OPEN time, UTC).
Use at least 2-3 years so the test spans bull, bear and sideways markets.
"""
import argparse

import pandas as pd

import strategy as S

TF = {"1h": 60, "2h": 120, "4h": 240, "6h": 360, "1d": 1440}


def fmt(df):
    return df.to_string(index=False, float_format=lambda x: f"{x:,.2f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--tf", default="4h", choices=list(TF))
    ap.add_argument("--capital", type=float, default=10_000)
    ap.add_argument("--train-days", type=int, default=365)
    ap.add_argument("--test-days", type=int, default=90)
    ap.add_argument("--risk", type=float, default=1.0)
    ap.add_argument("--leverage", type=float, default=2.0)
    ap.add_argument("--no-short", action="store_true")
    a = ap.parse_args()

    raw = S.normalize_ohlcv(pd.read_csv(a.csv), min_rows=300)
    bars = S.resample_complete(raw, TF[a.tf])
    bars_per_day = 1440 / TF[a.tf]
    base = S.Params(risk_pct=a.risk, leverage=a.leverage, allow_short=not a.no_short)
    if a.tf == "1d":
        base = S.replace(base, entry_n=20, exit_n=10)
    print(f"{len(bars):,} bars {a.tf} | {bars.timestamp.iloc[0]} -> {bars.timestamp.iloc[-1]} "
          f"({len(bars) / bars_per_day:,.0f} days)")
    if len(bars) / bars_per_day < 500:
        print("WARNING: < ~2 years of data. Results will be dominated by one market regime.")

    d = S.add_signals(bars, base)
    tr, eq, _ = S.backtest(d, base, capital=a.capital)
    m = S.calc_metrics(tr, eq, a.capital)
    print("\n== Full period (parameters fixed, NOT optimised) ==")
    print(pd.Series(m).to_string(float_format=lambda x: f"{x:,.2f}"))
    print(f"Buy & hold %: {S.buy_and_hold_pct(d):,.2f}")

    print("\n== Cost stress (1x = your fee/slippage/funding) ==")
    print(fmt(S.cost_stress(bars, base, capital=a.capital)[["Cost ×", "Return %", "Max DD %", "Profit Factor", "Avg R", "Trades"]]))

    grid = {"entry_n": [20, 30, 55], "atr_mult": [2.5, 3.0, 4.0]}
    print("\n== Parameter plateau (look for a broad profitable region, not a single peak) ==")
    scan = S.param_scan(bars, base, grid, a.capital)
    print(fmt(scan[["entry_n", "atr_mult", "Return %", "Max DD %", "Profit Factor", "Avg R", "SQN", "Trades"]]))

    tb, teb = int(a.train_days * bars_per_day), int(a.test_days * bars_per_day)
    if len(bars) >= tb + teb:
        folds, wtr, weq = S.walk_forward(bars, base, grid, tb, teb, a.capital)
        print("\n== Walk-forward (stitched out-of-sample) ==")
        print(fmt(folds))
        if not weq.empty:
            wm = S.calc_metrics(wtr, weq, a.capital)
            print(pd.Series(wm).to_string(float_format=lambda x: f"{x:,.2f}"))
    else:
        print("\nNot enough data for walk-forward with the requested windows.")


if __name__ == "__main__":
    main()
