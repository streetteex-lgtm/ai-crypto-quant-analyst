"""Engine tests. Run: python -m pytest -q test_engine.py

These check MECHANICS (no look-ahead, accounting, fills). They say nothing about real-market profitability.
"""
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

import strategy as S


def make_1h(seed=0, n=24 * 365 * 2, drift=0.0, vol=0.006, start="2023-01-01"):
    rng = np.random.default_rng(seed)
    r = rng.normal(drift, vol, n)
    close = 20_000 * np.exp(np.cumsum(r))
    open_ = np.r_[close[0], close[:-1]]
    spread = np.abs(rng.normal(0, vol * 0.6, n))
    high = np.maximum(open_, close) * (1 + spread)
    low = np.minimum(open_, close) * (1 - spread)
    ts = pd.date_range(start, periods=n, freq="1h", tz="UTC")
    return pd.DataFrame({"timestamp": ts, "open": open_, "high": high, "low": low, "close": close,
                         "volume": rng.uniform(10, 100, n)})


def make_4h(**kw):
    return S.resample_complete(make_1h(**kw), 240)


def test_resample_requires_complete_buckets():
    d = make_1h(n=24 * 10)
    full = S.resample_complete(d, 240)
    assert len(full) == 24 * 10 // 4
    holed = d.drop(index=5).reset_index(drop=True)          # one missing hourly bar kills exactly one 4H bucket
    assert len(S.resample_complete(holed, 240)) == len(full) - 1
    first = full.iloc[0]
    assert first.open == d.open.iloc[0] and first.close == d.close.iloc[3]
    assert first.high == d.high.iloc[:4].max() and first.low == d.low.iloc[:4].min()


def test_resample_from_15m():
    d = make_1h(n=24 * 5)
    # fabricate 15m by repeating each hour 4x with identical OHLC subdivisions
    rows = []
    for _, r in d.iterrows():
        for k in range(4):
            rows.append({**r.to_dict(), "timestamp": r.timestamp + pd.Timedelta(minutes=15 * k)})
    m15 = pd.DataFrame(rows)
    assert S.infer_base_minutes(m15.timestamp) == 15
    assert len(S.resample_complete(m15, 240)) == 24 * 5 // 4


def test_no_lookahead_in_signals():
    d = make_4h(seed=1)
    p = S.Params()
    full = S.add_signals(d, p)
    for k in (400, 900, 1500):
        part = S.add_signals(d.iloc[:k], p)
        cols = ["signal", "atr", "don_hi", "exit_lo", "ema_slow", "adx"]
        pd.testing.assert_frame_equal(part[cols].reset_index(drop=True), full[cols].iloc[:k].reset_index(drop=True))


def test_future_bar_change_cannot_change_past_trades():
    d = make_4h(seed=2)
    p = S.Params()
    t_full, _, _ = S.backtest(S.add_signals(d, p), p, 0, 1500)
    d2 = d.copy()
    d2.loc[1500:, ["open", "high", "low", "close"]] *= 3.0   # wildly alter data after the window
    t_alt, _, _ = S.backtest(S.add_signals(d2, p), p, 0, 1500)
    pd.testing.assert_frame_equal(t_full.reset_index(drop=True), t_alt.reset_index(drop=True))


@pytest.mark.parametrize("seed", [3, 4, 5])
def test_cash_reconciles_with_trades(seed):
    d = make_4h(seed=seed, drift=0.0002)
    p = S.Params()
    tr, eq, cash = S.backtest(S.add_signals(d, p), p, capital=10_000)
    assert len(tr) > 5
    assert cash == pytest.approx(10_000 + tr.pnl_net.sum(), rel=1e-9)
    assert eq.equity.iloc[-1] == pytest.approx(cash, rel=1e-9)
    assert (tr.exit_time >= tr.entry_time).all()
    # one position at a time
    assert (tr.entry_time.iloc[1:].to_numpy() >= tr.exit_time.iloc[:-1].to_numpy()).all()


def _manual_frame(rows):
    n = len(rows)
    d = pd.DataFrame(rows, columns=["open", "high", "low", "close"])
    d["timestamp"] = pd.date_range("2024-01-01", periods=n, freq="4h", tz="UTC")
    d["volume"] = 1.0
    d["atr"] = 10.0
    d["exit_lo"] = -np.inf
    d["exit_hi"] = np.inf
    d["signal"] = 0
    return d


def test_initial_stop_loses_about_one_R_and_same_bar_stop_works():
    rows = [(100, 101, 99, 100)] * 3 + [(100, 100.5, 60, 70)] + [(70, 71, 69, 70)] * 3
    d = _manual_frame(rows)
    d.loc[2, "signal"] = 1                      # signal on bar 2 close -> enter at bar 3 open, which also crashes
    p = S.Params(atr_mult=3.0, min_stop_cost_ratio=1.0, risk_pct=1.0)
    tr, eq, cash = S.backtest(d, p, capital=10_000)
    assert len(tr) == 1
    t = tr.iloc[0]
    assert t.reason == "Initial Stop" and t.bars == 0
    assert -1.4 < t.r_multiple < -0.9             # ~ -1R plus slippage/fee overhead


def test_gap_through_stop_fills_at_worse_open():
    rows = [(100, 101, 99, 100)] * 3 + [(100, 102, 99, 101)] + [(50, 52, 48, 50)] + [(50, 51, 49, 50)] * 2
    d = _manual_frame(rows)
    d.loc[2, "signal"] = 1
    p = S.Params(atr_mult=3.0, min_stop_cost_ratio=1.0)
    tr, _, _ = S.backtest(d, p, capital=10_000)
    t = tr.iloc[0]
    assert t.reason == "Stop Gap"
    assert t.exit < 50.01                          # filled at the 50 open (minus slippage), not at the ~70 stop
    assert -1.8 < t.r_multiple < -1.5              # (100-50)/30 = -1.67R: gap loss exceeds 1R, as in real markets


def test_trailing_stop_ratchets_and_never_loosens():
    rows = [(100, 101, 99, 100)] * 3 + [(100, 120, 99, 118), (118, 140, 117, 138), (138, 139, 100, 105), (105, 106, 104, 105)]
    d = _manual_frame(rows)
    d.loc[2, "signal"] = 1
    p = S.Params(atr_mult=3.0, min_stop_cost_ratio=1.0)
    tr, _, _ = S.backtest(d, p, capital=10_000)
    t = tr.iloc[0]
    assert t.reason == "Trailing Stop"
    assert t.pnl_net > 0 and t.exit > 100          # stop moved up to ~110 (140 - 30) and locked in a gain


def test_short_side_symmetry():
    rows = [(100, 101, 99, 100)] * 3 + [(100, 100.5, 80, 82), (82, 83, 55, 57), (57, 75, 56, 70), (70, 71, 69, 70)]
    d = _manual_frame(rows)
    d.loc[2, "signal"] = -1
    p = S.Params(atr_mult=3.0, min_stop_cost_ratio=1.0)
    tr, _, _ = S.backtest(d, p, capital=10_000)
    t = tr.iloc[0]
    assert t.side == "SHORT" and t.pnl_net > 0


def test_cost_filter_and_liquidation_guard_skip_trades():
    rows = [(100, 101, 99, 100)] * 3 + [(100, 101, 99, 100)] * 3
    d = _manual_frame(rows); d.loc[2, "signal"] = 1
    # stop distance = 30 (30%) at 5x leverage exceeds 80% of liquidation distance (19.5%) -> must be skipped
    tr, _, cash = S.backtest(d, S.Params(leverage=5.0, min_stop_cost_ratio=1.0), capital=10_000)
    assert tr.empty and cash == 10_000
    # tiny stop relative to costs -> skipped by the cost filter
    d["atr"] = 0.01
    tr, _, _ = S.backtest(d, S.Params(), capital=10_000)
    assert tr.empty


def test_higher_costs_never_improve_results():
    d = make_4h(seed=7, drift=0.0003)
    out = S.cost_stress(d, S.Params(), multipliers=(0.0, 1.0, 2.0, 4.0))
    assert list(out["Return %"]) == sorted(out["Return %"], reverse=True)


def test_walk_forward_is_chained_and_out_of_sample():
    d = make_4h(seed=8, drift=0.0002)
    grid = {"entry_n": [20, 30], "atr_mult": [2.5, 3.5]}
    folds, tr, eq = S.walk_forward(d, S.Params(), grid, train_bars=1500, test_bars=500, capital=10_000)
    assert len(folds) >= 3
    # test windows are contiguous, non-overlapping and strictly after the training window
    assert (folds.test_start.iloc[1:].to_numpy() > folds.test_end.iloc[:-1].to_numpy()).all()
    assert tr.exit_time.is_monotonic_increasing
    # chained capital: product of fold returns equals the stitched final equity
    prod = np.prod(1 + folds["test_return_%"] / 100) * 10_000
    assert eq.equity.iloc[-1] == pytest.approx(prod, rel=1e-6)


def test_mechanics_make_money_in_a_clean_trend_but_not_in_noise():
    p = S.Params()
    trend = make_4h(seed=9, drift=0.0006, vol=0.003)
    t1, e1, _ = S.backtest(S.add_signals(trend, p), p)
    assert e1.equity.iloc[-1] > 10_000 and t1.pnl_net.sum() > 0
    # in pure noise the same rules should not print money: average over seeds is not meaningfully positive
    res = []
    for sd in range(20, 32):
        d = make_4h(seed=sd, drift=0.0, vol=0.006)
        _, e, _ = S.backtest(S.add_signals(d, p), p)
        res.append(e.equity.iloc[-1] / 10_000 - 1)
    assert np.mean(res) < 0.10


def test_trail_stop_now_matches_backtest_ratchet():
    rows = [(100, 101, 99, 100)] * 3 + [(100, 120, 99, 118), (118, 140, 117, 138), (138, 139, 125, 130)]
    d = _manual_frame(rows)
    p = S.Params(atr_mult=3.0)
    # long entered at bar 3 open: ext 140 after bar 4 -> stop 140 - 3*10 = 110, never loosened afterwards
    assert S.trail_stop_now(d, p, 1, d.timestamp.iloc[3], 100.0) == pytest.approx(110.0)
    # short entered at bar 3 open at 100: initial stop 130, ratchets down as lows fall
    rows_s = [(100, 101, 99, 100)] * 3 + [(100, 100.5, 80, 82), (82, 83, 60, 62), (62, 70, 61, 65)]
    ds = _manual_frame(rows_s)
    assert S.trail_stop_now(ds, p, -1, ds.timestamp.iloc[3], 100.0) == pytest.approx(90.0)
