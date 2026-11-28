"""V7 engine: trend-following (Donchian breakout + ATR trailing stop) for futures-style simulation.

Pure pandas/numpy, no Streamlit, so it can be unit-tested and run from the CLI.

Design choices, each tied to published evidence (see CHANGELOG_V7.md):
  * Slower timeframe (4H / 1D) so that round-trip costs are a small fraction of the risk per trade.
  * Breakout entry in the direction of a slow EMA regime filter.
  * No fixed take-profit. Winners are exited by an ATR chandelier trailing stop and a Donchian exit channel.
  * Position size = fixed % of equity risked to the stop (volatility-scaled), with a notional cap.
  * Costs, funding and gap-aware stop fills are modelled; stop is checked before anything else intrabar.
  * Evaluation is rolling walk-forward on a small grid, not a single fixed split.
All signals use only data up to the close of bar i; orders fill from the open of bar i+1.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from itertools import product

import numpy as np
import pandas as pd

REQUIRED = ["timestamp", "open", "high", "low", "close", "volume"]


# --------------------------------------------------------------------------- parameters
@dataclass(frozen=True)
class Params:
    # signal
    entry_n: int = 30          # Donchian entry lookback (bars)
    exit_n: int = 15           # Donchian exit lookback (bars)
    atr_n: int = 14
    atr_mult: float = 3.0      # initial stop distance and chandelier distance, in ATR
    ema_fast: int = 50
    ema_slow: int = 200        # regime filter
    adx_min: float = 0.0       # 0 = off
    allow_short: bool = True
    # risk / sizing
    risk_pct: float = 1.0      # % of equity risked from entry to initial stop
    leverage: float = 2.0
    margin_cap_pct: float = 35.0
    # costs (per side)
    fee_pct: float = 0.05
    slip_pct: float = 0.03
    funding_8h_bps: float = 1.0  # positive = longs pay, shorts receive (typical OKX baseline is 1 bp)
    mmr_pct: float = 0.5
    # guards
    min_stop_cost_ratio: float = 8.0  # skip trade if stop distance < ratio x round-trip cost
    cooldown_bars: int = 1


# --------------------------------------------------------------------------- data
def normalize_ohlcv(df: pd.DataFrame, min_rows: int = 250) -> pd.DataFrame:
    d = df.copy()
    d.columns = [str(c).strip().lower() for c in d.columns]
    missing = set(REQUIRED) - set(d.columns)
    if missing:
        raise ValueError("CSV ขาดคอลัมน์: " + ", ".join(sorted(missing)))
    d["timestamp"] = pd.to_datetime(d.timestamp, utc=True, errors="coerce")
    for c in REQUIRED[1:]:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    d = d.dropna(subset=REQUIRED).sort_values("timestamp").drop_duplicates("timestamp")
    d = d[(d.close > 0) & (d.open > 0) & (d.high >= d.low) & (d.volume >= 0)].reset_index(drop=True)
    if len(d) < min_rows:
        raise ValueError(f"ข้อมูลมี {len(d)} แท่ง; ต้องมีอย่างน้อย {min_rows} แท่ง")
    return d[REQUIRED]


def infer_base_minutes(ts: pd.Series) -> int:
    step = ts.sort_values().diff().dropna().dt.total_seconds() / 60
    if step.empty:
        raise ValueError("ข้อมูลน้อยเกินไปที่จะตรวจกรอบเวลา")
    return int(round(step.median()))


def resample_complete(df: pd.DataFrame, target_minutes: int) -> pd.DataFrame:
    """Aggregate to a slower timeframe, keeping only buckets built from a full set of base bars.

    Buckets are aligned to the UTC epoch (4H -> 00/04/08/..., 1D -> 00:00 UTC). Timestamps are bar OPEN times.
    """
    base = infer_base_minutes(df.timestamp)
    if target_minutes < base or target_minutes % base:
        raise ValueError(f"กรอบเวลา {target_minutes}m ไม่หารลงตัวด้วยข้อมูลต้นทาง {base}m")
    need = target_minutes // base
    if need == 1:
        return df[REQUIRED].reset_index(drop=True)
    g = df.set_index("timestamp").resample(f"{target_minutes}min", label="left", closed="left", origin="epoch").agg(
        open=("open", "first"), high=("high", "max"), low=("low", "min"),
        close=("close", "last"), volume=("volume", "sum"), n=("close", "count"))
    g = g[g.n == need].drop(columns="n").dropna().reset_index()
    return g[REQUIRED]


# --------------------------------------------------------------------------- indicators / signals
def _wilder(s: pd.Series, n: int) -> pd.Series:
    return s.ewm(alpha=1 / n, adjust=False).mean()


def add_signals(df: pd.DataFrame, p: Params) -> pd.DataFrame:
    """Causal indicators and entry signal. signal[i] uses bars <= i only."""
    d = df[REQUIRED].copy().reset_index(drop=True)
    c, h, l = d.close, d.high, d.low
    prev = c.shift()
    tr = pd.concat([h - l, (h - prev).abs(), (l - prev).abs()], axis=1).max(axis=1)
    d["atr"] = _wilder(tr, p.atr_n)
    d["ema_fast"] = c.ewm(span=p.ema_fast, adjust=False).mean()
    d["ema_slow"] = c.ewm(span=p.ema_slow, adjust=False).mean()
    up, down = h.diff(), -l.diff()
    pdm = pd.Series(np.where((up > down) & (up > 0), up, 0.0), index=d.index)
    mdm = pd.Series(np.where((down > up) & (down > 0), down, 0.0), index=d.index)
    atr14 = _wilder(tr, 14).replace(0, np.nan)
    pdi, mdi = 100 * _wilder(pdm, 14) / atr14, 100 * _wilder(mdm, 14) / atr14
    dx = 100 * (pdi - mdi).abs() / (pdi + mdi).replace(0, np.nan)
    d["adx"] = _wilder(dx, 14).fillna(0)
    d["don_hi"] = h.rolling(p.entry_n).max().shift(1)   # prior N bars, excludes current
    d["don_lo"] = l.rolling(p.entry_n).min().shift(1)
    d["exit_lo"] = l.rolling(p.exit_n).min()            # includes current bar; used for NEXT bar's stop
    d["exit_hi"] = h.rolling(p.exit_n).max()
    up_reg = (d.ema_fast > d.ema_slow) & (c > d.ema_slow)
    dn_reg = (d.ema_fast < d.ema_slow) & (c < d.ema_slow)
    d["regime"] = np.select([up_reg, dn_reg], ["UPTREND", "DOWNTREND"], default="NEUTRAL")
    adx_ok = d.adx >= p.adx_min
    long_sig = (c > d.don_hi) & up_reg & adx_ok
    short_sig = (c < d.don_lo) & dn_reg & adx_ok & bool(p.allow_short)
    sig = np.where(long_sig, 1, np.where(short_sig, -1, 0)).astype(int)
    sig[: max(p.ema_slow, p.entry_n, p.exit_n, p.atr_n) + 2] = 0  # warm-up
    d["signal"] = sig
    d["signal_label"] = np.select([d.signal == 1, d.signal == -1], ["LONG", "SHORT"], default="WAIT")
    return d


# --------------------------------------------------------------------------- sizing (shared by backtest and paper trading)
def entry_allowed(entry: float, stop_dist: float, p: Params) -> bool:
    """Cost filter (stop must be wide enough vs round-trip cost) and liquidation guard (stop well inside liquidation)."""
    rt_cost = 2 * (p.fee_pct + p.slip_pct) / 100
    liq_dist = 1 / p.leverage - p.mmr_pct / 100
    return stop_dist / entry >= p.min_stop_cost_ratio * rt_cost and stop_dist / entry < 0.8 * liq_dist


def position_size(cash: float, entry: float, stop_dist: float, p: Params):
    """Quantity that risks risk_pct of cash from entry to stop INCLUDING round-trip fees+slippage, capped by margin."""
    cost_unit = stop_dist + entry * 2 * (p.fee_pct + p.slip_pct) / 100
    qty = min(cash * p.risk_pct / 100 / cost_unit, cash * p.margin_cap_pct / 100 * p.leverage / entry)
    return qty, cost_unit


# --------------------------------------------------------------------------- backtest
def _exit_hit(pos: dict, o: float, h: float, l: float):
    """Return (raw_price, reason) if the stop is hit in this bar, else None. Gap beyond the stop fills at the open."""
    s, stop = pos["side"], pos["stop"]
    if s == 1:
        if o <= stop:
            return o, "Stop Gap"
        if l <= stop:
            return stop, "Trailing Stop" if pos["trailed"] else "Initial Stop"
    else:
        if o >= stop:
            return o, "Stop Gap"
        if h >= stop:
            return stop, "Trailing Stop" if pos["trailed"] else "Initial Stop"
    return None


def backtest(d: pd.DataFrame, p: Params, start: int = 0, end: int | None = None,
             capital: float = 10_000.0, coin: str = ""):
    """Single-position futures-style simulation on d (output of add_signals) over bars [start, end).

    Flat at the start of the slice and flat (force-closed) at its end. Returns (trades, equity, final_cash).
    """
    n = len(d)
    end = n if end is None else min(end, n)
    o, h, l, c = (d[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    atr, ex_lo, ex_hi = (d[k].to_numpy(float) for k in ("atr", "exit_lo", "exit_hi"))
    sig = d.signal.to_numpy(int)
    ts = list(d.timestamp)
    bar = ts[1] - ts[0] if n > 1 else pd.Timedelta(hours=1)
    fee, slip = p.fee_pct / 100, p.slip_pct / 100
    fr = p.funding_8h_bps / 1e4

    cash = float(capital)
    pos = None
    trades, eq_t, eq_v = [], [], []
    next_ok = max(start, 1) + 1

    def settle(pos, raw_px, reason, i, exit_time):
        s = pos["side"]
        fill = raw_px * (1 - slip if s == 1 else 1 + slip)
        gross = (fill - pos["entry"]) * pos["qty"] * s
        exit_fee = fill * pos["qty"] * fee
        hours = max(0.0, (exit_time - pos["time"]).total_seconds() / 3600)
        funding = pos["notional"] * fr * int(hours // 8) * s
        net = gross - pos["entry_fee"] - exit_fee - funding
        rec = {"coin": coin, "entry_time": pos["time"], "exit_time": exit_time,
               "side": "LONG" if s == 1 else "SHORT", "entry": pos["entry"], "exit": fill,
               "qty": pos["qty"], "notional": pos["notional"], "pnl_gross": gross,
               "entry_fee": pos["entry_fee"], "exit_fee": exit_fee, "funding_cost": funding,
               "pnl_net": net, "r_multiple": net / pos["risk_cash"], "bars": i - pos["i"], "reason": reason}
        return rec, gross - exit_fee - funding

    for i in range(max(start, 1), end):
        exited = False
        if pos is not None:
            hit = _exit_hit(pos, o[i], h[i], l[i])
            if hit:
                rec, dc = settle(pos, hit[0], hit[1], i, ts[i])
                trades.append(rec); cash += dc; pos = None; exited = True
                next_ok = i + max(1, p.cooldown_bars)

        if pos is None and not exited and i >= next_ok and sig[i - 1] != 0 and np.isfinite(atr[i - 1]) and atr[i - 1] > 0 and cash > 0:
            s = int(sig[i - 1])
            entry = o[i] * (1 + slip if s == 1 else 1 - slip)
            stop_dist = atr[i - 1] * p.atr_mult
            if entry_allowed(entry, stop_dist, p):
                qty, cost_unit = position_size(cash, entry, stop_dist, p)
                notional = qty * entry
                entry_fee = notional * fee
                if qty > 0 and np.isfinite(qty) and notional / p.leverage + entry_fee <= cash:
                    cash -= entry_fee
                    pos = {"side": s, "entry": entry, "stop": entry - s * stop_dist, "qty": qty, "time": ts[i], "i": i,
                           "entry_fee": entry_fee, "notional": notional, "risk_cash": qty * cost_unit,
                           "ext": o[i], "trailed": False}
                    hit = _exit_hit(pos, o[i], h[i], l[i])  # entry bar can also stop out
                    if hit:
                        rec, dc = settle(pos, hit[0], hit[1], i, ts[i])
                        trades.append(rec); cash += dc; pos = None
                        next_ok = i + max(1, p.cooldown_bars)

        if pos is not None and np.isfinite(atr[i]):  # ratchet the stop with this bar's information, effective next bar
            if pos["side"] == 1:
                pos["ext"] = max(pos["ext"], h[i])
                cand = max(pos["ext"] - p.atr_mult * atr[i], ex_lo[i] if np.isfinite(ex_lo[i]) else -np.inf)
                if cand > pos["stop"]:
                    pos["stop"], pos["trailed"] = cand, True
            else:
                pos["ext"] = min(pos["ext"], l[i])
                cand = min(pos["ext"] + p.atr_mult * atr[i], ex_hi[i] if np.isfinite(ex_hi[i]) else np.inf)
                if cand < pos["stop"]:
                    pos["stop"], pos["trailed"] = cand, True

        unreal = (c[i] - pos["entry"]) * pos["qty"] * pos["side"] if pos else 0.0
        eq_t.append(ts[i]); eq_v.append(cash + unreal)

    if pos is not None and eq_t:
        i = end - 1
        rec, dc = settle(pos, c[i], "End of test", i, ts[i] + bar)
        trades.append(rec); cash += dc
        eq_v[-1] = cash
    eq = pd.DataFrame({"timestamp": eq_t, "equity": eq_v})
    if not eq.empty:
        eq["drawdown_pct"] = (eq.equity / eq.equity.cummax() - 1) * 100
    return pd.DataFrame(trades), eq, cash


# --------------------------------------------------------------------------- metrics
def sqn(r: pd.Series) -> float:
    """Van Tharp's System Quality Number on per-trade R-multiples."""
    r = pd.Series(r).dropna()
    if len(r) < 2 or r.std(ddof=1) == 0:
        return 0.0
    return float(r.mean() / r.std(ddof=1) * np.sqrt(len(r)))


def calc_metrics(trades: pd.DataFrame, equity: pd.DataFrame, capital: float) -> dict:
    final = float(equity.equity.iloc[-1]) if not equity.empty else float(capital)
    ret = (final / capital - 1) * 100
    days = (equity.timestamp.iloc[-1] - equity.timestamp.iloc[0]).total_seconds() / 86400 if len(equity) > 1 else 0
    cagr = ((final / capital) ** (365 / days) - 1) * 100 if days >= 60 and final > 0 else np.nan
    sharpe = np.nan
    if days >= 20:
        dr = equity.set_index("timestamp").equity.resample("1D").last().dropna().pct_change().dropna()
        if len(dr) > 5 and dr.std() > 0:
            sharpe = float(dr.mean() / dr.std() * np.sqrt(365))
    if trades.empty:
        return {"Return %": ret, "CAGR %": cagr, "Sharpe": sharpe, "Max DD %": float(equity.drawdown_pct.min()) if not equity.empty else 0.0,
                "Trades": 0, "Win Rate %": 0.0, "Profit Factor": 0.0, "Avg R": 0.0, "SQN": 0.0, "Payoff": 0.0,
                "Expectancy USDT": 0.0, "Fees+Funding USDT": 0.0}
    w, ls = trades.loc[trades.pnl_net > 0, "pnl_net"], trades.loc[trades.pnl_net < 0, "pnl_net"]
    pf = w.sum() / abs(ls.sum()) if ls.sum() < 0 else (np.inf if w.sum() > 0 else 0.0)
    payoff = (w.mean() / abs(ls.mean())) if len(w) and len(ls) else np.nan
    return {"Return %": ret, "CAGR %": cagr, "Sharpe": sharpe, "Max DD %": float(equity.drawdown_pct.min()),
            "Trades": int(len(trades)), "Win Rate %": float((trades.pnl_net > 0).mean() * 100),
            "Profit Factor": float(pf), "Avg R": float(trades.r_multiple.mean()), "SQN": sqn(trades.r_multiple),
            "Payoff": float(payoff), "Expectancy USDT": float(trades.pnl_net.mean()),
            "Fees+Funding USDT": float((trades.entry_fee + trades.exit_fee + trades.funding_cost).sum())}


def buy_and_hold_pct(d: pd.DataFrame, start: int = 0, end: int | None = None) -> float:
    end = len(d) if end is None else end
    return float(d.close.iloc[end - 1] / d.close.iloc[start] - 1) * 100


# --------------------------------------------------------------------------- research helpers
def param_scan(df: pd.DataFrame, base: Params, grid: dict, capital: float = 10_000.0, coin: str = "") -> pd.DataFrame:
    """Full-sample metrics for every grid combination (use to check for a robust plateau, not to pick a winner)."""
    keys, rows = list(grid), []
    for combo in product(*grid.values()):
        p = replace(base, **dict(zip(keys, combo)))
        tr, eq, _ = backtest(add_signals(df, p), p, capital=capital, coin=coin)
        rows.append({**dict(zip(keys, combo)), **calc_metrics(tr, eq, capital)})
    return pd.DataFrame(rows)


def cost_stress(df: pd.DataFrame, p: Params, multipliers=(0.0, 1.0, 2.0, 3.0), capital: float = 10_000.0) -> pd.DataFrame:
    d = add_signals(df, p)
    rows = []
    for m in multipliers:
        q = replace(p, fee_pct=p.fee_pct * m, slip_pct=p.slip_pct * m, funding_8h_bps=p.funding_8h_bps * m)
        tr, eq, _ = backtest(d, q, capital=capital)
        rows.append({"Cost ×": m, **calc_metrics(tr, eq, capital)})
    return pd.DataFrame(rows)


def walk_forward(df: pd.DataFrame, base: Params, grid: dict, train_bars: int, test_bars: int,
                 capital: float = 10_000.0, min_trades: int = 8, coin: str = ""):
    """Rolling walk-forward. For each fold pick the grid point with the best train SQN (>= min_trades),
    then trade the following test window with it. Capital is carried across test windows, so the stitched
    curve is a genuine out-of-sample equity curve. Falls back to `base` when no combination qualifies."""
    keys = list(grid)
    cands = []
    for combo in product(*grid.values()):
        p = replace(base, **dict(zip(keys, combo)))
        cands.append((combo, p, add_signals(df, p)))
    base_d = add_signals(df, base)
    n, cash = len(df), float(capital)
    folds, all_tr, all_eq = [], [], []
    s = 0
    while s + train_bars + test_bars <= n:
        a, b, e = s, s + train_bars, s + train_bars + test_bars
        best, best_score = None, -np.inf
        for combo, p, d in cands:
            tr, _, _ = backtest(d, p, a, b, capital, coin)
            if len(tr) >= min_trades:
                sc = sqn(tr.r_multiple)
                if sc > best_score:
                    best, best_score = (combo, p, d), sc
        combo, p, d = best if best is not None else (None, base, base_d)
        start_cash = cash
        tr, eq, cash = backtest(d, p, b, e, cash, coin)
        if not tr.empty:
            tr["fold"] = len(folds) + 1; all_tr.append(tr)
        if not eq.empty:
            all_eq.append(eq)
        folds.append({"fold": len(folds) + 1, "test_start": df.timestamp.iloc[b], "test_end": df.timestamp.iloc[e - 1],
                      **({k: v for k, v in zip(keys, combo)} if combo else {k: getattr(base, k) for k in keys}),
                      "train_SQN": best_score if best is not None else np.nan,
                      "test_return_%": (cash / start_cash - 1) * 100, "test_trades": len(tr),
                      "buy_hold_%": buy_and_hold_pct(df, b, e)})
        s += test_bars
    trades = pd.concat(all_tr, ignore_index=True) if all_tr else pd.DataFrame()
    eq = pd.concat(all_eq, ignore_index=True) if all_eq else pd.DataFrame(columns=["timestamp", "equity"])
    if not eq.empty:
        eq["drawdown_pct"] = (eq.equity / eq.equity.cummax() - 1) * 100
    return pd.DataFrame(folds), trades, eq


def trail_stop_now(d: pd.DataFrame, p: Params, side: int, entry_time, entry_price: float) -> float:
    """Current trailing-stop level for an open position, using the same ratchet as the backtest."""
    idx = d.index[d.timestamp >= pd.Timestamp(entry_time)]
    i0 = int(idx[0]) if len(idx) else len(d) - 1
    a0 = d.atr.iloc[max(i0 - 1, 0)]
    stop = entry_price - side * a0 * p.atr_mult
    ext = entry_price
    for i in range(i0, len(d)):
        a = d.atr.iloc[i]
        if side == 1:
            ext = max(ext, d.high.iloc[i]); cand = max(ext - p.atr_mult * a, d.exit_lo.iloc[i]); stop = max(stop, cand) if np.isfinite(cand) else stop
        else:
            ext = min(ext, d.low.iloc[i]); cand = min(ext + p.atr_mult * a, d.exit_hi.iloc[i]); stop = min(stop, cand) if np.isfinite(cand) else stop
    return float(stop)
