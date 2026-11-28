import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import ccxt
from datetime import datetime, timezone, timedelta

st.set_page_config(page_title="AI Crypto Quant Analyst V5", page_icon="📈", layout="wide")

COINS = {
    "BTC": ["BTC/USDT"],
    "ETH": ["ETH/USDT"],
    "PI": ["PI/USDT", "PI/USDT:USDT"],
    "HYPE": ["HYPE/USDT", "HYPE/USDT:USDT"],
}
REQUIRED = ["timestamp", "open", "high", "low", "close", "volume"]
APP_VERSION = "V5.0"

st.title("AI Crypto Quant Analyst V5")
st.caption("Balanced Strategy B | OKX public market data | 15m execution + completed 1H confirmation | Backtest & Paper Trading")

st.info(
    "ระบบเพื่อการศึกษาและจำลองเท่านั้น ใช้ OKX public OHLCV ไม่มี private API "
    "และไม่มีการส่งคำสั่งซื้อขายเงินจริง กลยุทธ์เป็น Adaptive Rule-based ไม่ใช่โมเดล ML"
)

with st.sidebar:
    st.header("ตั้งค่าระบบ")
    coin = st.selectbox("เหรียญหลัก", list(COINS), index=0)
    history_days = st.selectbox("ช่วงข้อมูลตลาดย้อนหลัง", [30, 60, 90, 180], index=2,
                                format_func=lambda x: f"{x} วัน")
    fee_pct = st.number_input("ค่าธรรมเนียมต่อข้าง (%)", 0.0, 1.0, 0.10, 0.01)
    slippage_pct = st.number_input("Slippage ต่อข้าง (%)", 0.0, 1.0, 0.05, 0.01)
    initial_cash = st.number_input("เงินทุนจำลอง (USDT)", 100.0, 1_000_000.0, 10000.0, 500.0)
    risk_pct = st.slider("ความเสี่ยงต่อรายการ (%)", 0.25, 2.0, 0.75, 0.25)
    rr = st.slider("Risk / Reward", 1.25, 3.5, 2.0, 0.25)
    max_exposure = st.slider("วงเงินสถานะสูงสุด (% ของทุน)", 25, 100, 75, 5)
    st.caption("Balanced defaults: risk 0.75%, SL 1.5 ATR, score 5/6, exposure cap 75%.")

@st.cache_data(ttl=180, show_spinner=False)
def fetch_okx_history(coin_name, timeframe, days):
    """Fetch public OHLCV with pagination; excludes the currently-forming candle."""
    ex = ccxt.okx({"enableRateLimit": True, "timeout": 30000})
    markets = ex.load_markets()
    symbol = next((s for s in COINS[coin_name] if s in markets and markets[s].get("active", True)), None)
    if symbol is None:
        raise ValueError(f"ไม่พบคู่ตลาดที่รองรับสำหรับ {coin_name} บน OKX")
    tf_ms = ex.parse_timeframe(timeframe) * 1000
    now_ms = ex.milliseconds()
    since = now_ms - int(days * 24 * 60 * 60 * 1000)
    rows, seen = [], set()
    page_limit = 300
    # Paginate forward from the requested start. Guard against APIs that repeat pages.
    for _ in range(80):
        batch = ex.fetch_ohlcv(symbol, timeframe=timeframe, since=since, limit=page_limit)
        if not batch:
            break
        fresh = [r for r in batch if r[0] not in seen]
        rows.extend(fresh)
        seen.update(r[0] for r in fresh)
        newest = max(r[0] for r in batch)
        next_since = newest + tf_ms
        if next_since <= since or next_since >= now_ms:
            break
        since = next_since
        if len(batch) < page_limit:
            break
    if not rows:
        raise ValueError(f"OKX ไม่ส่งข้อมูล {timeframe} สำหรับ {symbol}")
    d = pd.DataFrame(rows, columns=REQUIRED)
    d["timestamp"] = pd.to_datetime(d.timestamp, unit="ms", utc=True)
    d = d.drop_duplicates("timestamp").sort_values("timestamp").reset_index(drop=True)
    for c in ["open", "high", "low", "close", "volume"]:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    d = d.dropna(subset=REQUIRED)
    # Keep only fully closed candles.
    now = pd.Timestamp.now(tz="UTC")
    d = d[d.timestamp + pd.Timedelta(milliseconds=tf_ms) <= now].reset_index(drop=True)
    if len(d) < 220:
        raise ValueError(f"แท่งข้อมูลปิดสมบูรณ์มีเพียง {len(d)} แท่ง ต้องการอย่างน้อย 220")
    return d, symbol

def normalize_ohlcv(df):
    d = df.copy()
    d.columns = [str(c).strip().lower() for c in d.columns]
    missing = set(REQUIRED) - set(d.columns)
    if missing:
        raise ValueError("CSV ขาดคอลัมน์: " + ", ".join(sorted(missing)))
    d["timestamp"] = pd.to_datetime(d.timestamp, utc=True, errors="coerce")
    for c in ["open", "high", "low", "close", "volume"]:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    d = d.dropna(subset=REQUIRED).sort_values("timestamp").drop_duplicates("timestamp")
    d = d[(d.close > 0) & (d.high >= d.low) & (d.volume >= 0)].reset_index(drop=True)
    if len(d) < 250:
        raise ValueError(f"ข้อมูลมี {len(d)} แท่ง ต้องมีอย่างน้อย 250 แท่ง 15m")
    return d

def indicators(df):
    d = df.copy().sort_values("timestamp").drop_duplicates("timestamp").reset_index(drop=True)
    for n in (20, 50, 200):
        d[f"ema{n}"] = d.close.ewm(span=n, adjust=False).mean()
    delta = d.close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1/14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1/14, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    d["rsi"] = (100 - 100 / (1 + rs)).fillna(50)
    e12, e26 = d.close.ewm(span=12, adjust=False).mean(), d.close.ewm(span=26, adjust=False).mean()
    d["macd"] = e12 - e26
    d["macd_signal"] = d.macd.ewm(span=9, adjust=False).mean()
    prev = d.close.shift()
    tr = pd.concat([(d.high-d.low), (d.high-prev).abs(), (d.low-prev).abs()], axis=1).max(axis=1)
    d["atr"] = tr.ewm(alpha=1/14, adjust=False).mean()
    d["atr_pct"] = d.atr / d.close * 100
    d["vol_sma20"] = d.volume.rolling(20).mean()
    up, down = d.high.diff(), -d.low.diff()
    plus_dm = pd.Series(np.where((up > down) & (up > 0), up, 0.0), index=d.index)
    minus_dm = pd.Series(np.where((down > up) & (down > 0), down, 0.0), index=d.index)
    atr_safe = tr.ewm(alpha=1/14, adjust=False).mean().replace(0, np.nan)
    plus_di = 100 * plus_dm.ewm(alpha=1/14, adjust=False).mean() / atr_safe
    minus_di = 100 * minus_dm.ewm(alpha=1/14, adjust=False).mean() / atr_safe
    dx = 100 * (plus_di-minus_di).abs() / (plus_di+minus_di).replace(0, np.nan)
    d["adx"] = dx.ewm(alpha=1/14, adjust=False).mean().fillna(0)
    d["ema50_slope"] = d.ema50.pct_change(5) * 100
    return d

def build_signals(df15, df1h):
    a = indicators(df15)
    h = indicators(df1h)[["timestamp", "close", "ema50", "ema200", "adx"]].rename(
        columns={"close":"h_close", "ema50":"h_ema50", "ema200":"h_ema200", "adx":"h_adx"})
    # A 1H candle becomes usable only at its close time.
    h["timestamp"] = h.timestamp + pd.Timedelta(hours=1)
    a = pd.merge_asof(a.sort_values("timestamp"), h.sort_values("timestamp"),
                      on="timestamp", direction="backward")
    a["trend_up"] = (a.h_ema50 > a.h_ema200) & (a.h_close > a.h_ema200)
    a["trend_down"] = (a.h_ema50 < a.h_ema200) & (a.h_close < a.h_ema200)
    a["regime"] = np.select(
        [a.trend_up & (a.adx >= 18), a.trend_down & (a.adx >= 18), a.adx < 16],
        ["UPTREND", "DOWNTREND", "RANGE"], default="MIXED")
    a["vol_ok"] = a.volume > a.vol_sma20
    # Adaptive rule: trend regime uses 5/6; mixed conditions are blocked; range is WAIT.
    a["long_score"] = (
        a.trend_up.astype(int) + (a.close > a.ema20).astype(int)
        + ((a.rsi >= 50) & (a.rsi <= 68)).astype(int)
        + (a.macd > a.macd_signal).astype(int) + a.vol_ok.astype(int)
        + (a.adx >= 18).astype(int)
    )
    a["short_score"] = (
        a.trend_down.astype(int) + (a.close < a.ema20).astype(int)
        + ((a.rsi >= 32) & (a.rsi <= 50)).astype(int)
        + (a.macd < a.macd_signal).astype(int) + a.vol_ok.astype(int)
        + (a.adx >= 18).astype(int)
    )
    a["signal"] = np.select(
        [(a.long_score >= 5) & a.trend_up & (a.adx >= 18),
         (a.short_score >= 5) & a.trend_down & (a.adx >= 18)],
        [1, -1], default=0)
    a["signal_label"] = np.select([a.signal == 1, a.signal == -1],
                                   ["LONG", "SHORT"], default="WAIT")
    return a

def make_hourly_from_15m(df):
    """Build only fully completed 1H candles from 15m OHLCV."""
    d = df.copy().sort_values("timestamp").drop_duplicates("timestamp")
    hourly = (d.set_index("timestamp").resample("1h", label="left", closed="left").agg(
        {"open":"first","high":"max","low":"min","close":"last","volume":"sum"})
        .dropna().reset_index())
    if d.empty or hourly.empty:
        return hourly
    # 15m timestamps are candle-open times; the final available 15m candle closes 15m later.
    last_15m_close = pd.Timestamp(d.timestamp.iloc[-1]) + pd.Timedelta(minutes=15)
    hourly = hourly[hourly.timestamp + pd.Timedelta(hours=1) <= last_15m_close]
    return hourly.reset_index(drop=True)

def run_backtest(sig, starting_cash, fee_pct, slip_pct, risk_pct, rr,
                 max_exposure_pct, coin_name, cooldown_bars=4):
    """
    Causal single-position backtest:
    next-open entries, no same-bar re-entry after intrabar exit,
    fresh-signal-only entries, cooldown after exits, conservative SL/TP tie-break.
    """
    cash = float(starting_cash)
    fee, slip = fee_pct/100, slip_pct/100
    trades, equity_rows, pos = [], [], None
    peak = cash
    next_entry_bar = 1

    for i in range(1, len(sig)):
        row, prev = sig.iloc[i], sig.iloc[i-1]
        ts = row.timestamp
        had_position_at_bar_open = pos is not None
        exited_this_bar = False

        if pos is not None:
            stop_hit = row.low <= pos["stop"] if pos["side"] == 1 else row.high >= pos["stop"]
            target_hit = row.high >= pos["target"] if pos["side"] == 1 else row.low <= pos["target"]
            exit_raw, reason = (pos["stop"], "Stop Loss") if stop_hit else (
                (pos["target"], "Take Profit") if target_hit else (None, None))
            if exit_raw is not None:
                exit_fill = exit_raw * (1-slip if pos["side"] == 1 else 1+slip)
                gross = (exit_fill-pos["entry"]) * pos["qty"] * pos["side"]
                exit_fee = abs(exit_fill*pos["qty"]) * fee
                net = gross - exit_fee - pos["entry_fee"]
                cash += gross - exit_fee
                trades.append({"coin":coin_name, "entry_time":pos["time"], "exit_time":ts,
                               "side":"LONG" if pos["side"] == 1 else "SHORT",
                               "entry":pos["entry"], "exit":exit_fill, "qty":pos["qty"],
                               "pnl_net":net, "reason":reason,
                               "entry_fee":pos["entry_fee"], "exit_fee":exit_fee})
                pos = None
                exited_this_bar = True
                next_entry_bar = i + max(1, int(cooldown_bars))

        can_consider_entry = (not had_position_at_bar_open and not exited_this_bar
                              and pos is None and i >= next_entry_bar)
        if can_consider_entry:
            signal_now = int(prev.signal) if pd.notna(prev.signal) else 0
            signal_before = int(sig.iloc[i-2].signal) if i >= 2 and pd.notna(sig.iloc[i-2].signal) else 0
            fresh_signal = signal_now != 0 and signal_now != signal_before
            if fresh_signal and pd.notna(prev.atr) and prev.atr > 0:
                side = signal_now
                raw_entry = float(row.open)
                entry = raw_entry * (1+slip if side == 1 else 1-slip)
                stop_dist = float(prev.atr) * 1.5
                risk_cash = max(cash, 0) * risk_pct/100
                qty_risk = risk_cash / stop_dist if stop_dist > 0 else 0
                qty_cap = max(cash, 0) * (max_exposure_pct/100) / entry if entry > 0 else 0
                qty = min(qty_risk, qty_cap)
                if qty > 0 and np.isfinite(qty):
                    entry_fee = abs(entry*qty)*fee
                    cash -= entry_fee
                    pos = {"side":side, "entry":entry, "stop":entry-side*stop_dist,
                           "target":entry+side*stop_dist*rr, "qty":qty, "time":ts,
                           "entry_fee":entry_fee}

        unrealized = ((float(row.close)-pos["entry"])*pos["qty"]*pos["side"]) if pos else 0.0
        marked = cash + unrealized
        peak = max(peak, marked)
        equity_rows.append({"timestamp":ts, "equity":marked,
                            "drawdown_pct":(marked/peak-1)*100 if peak else 0})

    if pos is not None and len(sig):
        last = sig.iloc[-1]
        px = float(last.close) * (1-slip if pos["side"] == 1 else 1+slip)
        gross = (px-pos["entry"])*pos["qty"]*pos["side"]
        exit_fee = abs(px*pos["qty"])*fee
        net = gross-exit_fee-pos["entry_fee"]
        cash += gross-exit_fee
        trades.append({"coin":coin_name, "entry_time":pos["time"], "exit_time":last.timestamp,
                       "side":"LONG" if pos["side"] == 1 else "SHORT", "entry":pos["entry"],
                       "exit":px, "qty":pos["qty"], "pnl_net":net,
                       "reason":"End of test", "entry_fee":pos["entry_fee"], "exit_fee":exit_fee})
        if equity_rows:
            peak = max(peak, cash)
            equity_rows[-1]["equity"] = cash
            equity_rows[-1]["drawdown_pct"] = (cash/peak-1)*100 if peak else 0
    return pd.DataFrame(trades), pd.DataFrame(equity_rows), cash

def calc_metrics(trades, equity, starting_cash):
    final = float(equity.equity.iloc[-1]) if not equity.empty else float(starting_cash)
    ret = (final/starting_cash-1)*100 if starting_cash else 0
    wins = trades.loc[trades.pnl_net > 0, "pnl_net"] if not trades.empty else pd.Series(dtype=float)
    losses = trades.loc[trades.pnl_net < 0, "pnl_net"] if not trades.empty else pd.Series(dtype=float)
    pf = wins.sum()/abs(losses.sum()) if losses.sum() < 0 else (float("inf") if wins.sum() > 0 else 0.0)
    return {"Return %":ret, "Win Rate %":float((trades.pnl_net > 0).mean()*100) if len(trades) else 0.0,
            "Profit Factor":float(pf), "Max DD %":float(equity.drawdown_pct.min()) if not equity.empty else 0.0,
            "Trades":int(len(trades)), "Expectancy (USDT)":float(trades.pnl_net.mean()) if len(trades) else 0.0}

def show_metrics(m):
    cols = st.columns(6)
    for c, (key, value) in zip(cols, m.items()):
        c.metric(key, "∞" if isinstance(value, (float, np.floating)) and np.isinf(value) else
                 (f"{value:,.2f}" if isinstance(value, (int, float, np.number)) else str(value)))

def get_live_pair_data(name, days):
    d15, symbol = fetch_okx_history(name, "15m", days)
    d1h, _ = fetch_okx_history(name, "1h", days)
    return d15, d1h, symbol

tabs = st.tabs(["ตลาดและสัญญาณ", "Backtest", "Paper Trading", "คู่มือ"])

with tabs[0]:
    st.subheader("ตลาด OKX และสัญญาณ")
    st.caption("โหลดข้อมูลย้อนหลังแบบแบ่งหน้า และใช้เฉพาะแท่งที่ปิดสมบูรณ์")
    b1, b2 = st.columns([1, 3])
    with b1:
        scan_all = st.button("สแกนทั้ง 4 เหรียญ", type="primary", use_container_width=True)
        load_one = st.button(f"โหลด {coin}", use_container_width=True)
    if scan_all or load_one:
        targets = list(COINS) if scan_all else [coin]
        rows = []
        progress = st.progress(0)
        for n, name in enumerate(targets, 1):
            try:
                d15, d1h, symbol = get_live_pair_data(name, history_days)
                sig = build_signals(d15, d1h)
                st.session_state[f"v5_m15_{name}"] = d15
                st.session_state[f"v5_m1h_{name}"] = d1h
                st.session_state[f"v5_sig_{name}"] = sig
                last = sig.iloc[-1]
                rows.append({"Coin":name, "OKX pair":symbol, "Signal":last.signal_label,
                             "Regime":last.regime, "Score":int(max(last.long_score,last.short_score)),
                             "RSI":round(float(last.rsi),1), "ADX":round(float(last.adx),1),
                             "Close":float(last.close), "Closed candle UTC":str(last.timestamp)})
            except Exception as exc:
                rows.append({"Coin":name, "OKX pair":"—", "Signal":"NO DATA", "Regime":"—",
                             "Score":"—", "RSI":"—", "ADX":"—", "Close":"—", "Closed candle UTC":str(exc)})
            progress.progress(n/len(targets))
        st.session_state["v5_scan_rows"] = rows
    if "v5_scan_rows" in st.session_state:
        st.dataframe(pd.DataFrame(st.session_state.v5_scan_rows), use_container_width=True, hide_index=True)
    if f"v5_sig_{coin}" in st.session_state:
        sig = st.session_state[f"v5_sig_{coin}"]
        last = sig.iloc[-1]
        c1,c2,c3,c4 = st.columns(4)
        c1.metric("Signal", last.signal_label)
        c2.metric("Regime", last.regime)
        c3.metric("Score", f"{int(max(last.long_score,last.short_score))}/6")
        c4.metric("RSI / ADX", f"{last.rsi:.1f} / {last.adx:.1f}")
        st.caption(f"{coin} | Last completed 15m candle: {last.timestamp} UTC | Close: {last.close:,.8f}")
        fig = go.Figure()
        fig.add_trace(go.Candlestick(x=sig.timestamp, open=sig.open, high=sig.high, low=sig.low,
                                     close=sig.close, name="15m"))
        fig.add_trace(go.Scatter(x=sig.timestamp, y=sig.ema20, name="EMA 20"))
        fig.add_trace(go.Scatter(x=sig.timestamp, y=sig.ema50, name="EMA 50"))
        fig.update_layout(height=500, xaxis_rangeslider_visible=False)
        st.plotly_chart(fig, use_container_width=True)
        st.dataframe(sig[["timestamp","close","ema20","ema50","rsi","macd","adx","regime",
                          "long_score","short_score","signal_label"]].tail(30),
                     use_container_width=True, hide_index=True)
    else:
        st.info("กดโหลดข้อมูลหรือสแกนตลาดก่อน")

with tabs[1]:
    st.subheader("Backtest — Balanced Strategy B | V5 Execution Fixes")
    st.write("1H EMA50/200 ยืนยันทิศทาง + 15m คะแนนอย่างน้อย 5/6 + ADX ≥ 18; SL 1.5 ATR; TP ตาม Risk/Reward; เข้าเฉพาะสัญญาณใหม่และพัก 4 แท่งหลังปิดสถานะ")
    uploaded = st.file_uploader("อัปโหลด CSV OHLCV 15m (timestamp, open, high, low, close, volume)",
                                type=["csv"], key="v5_csv")
    bt_coin = st.selectbox("เหรียญของข้อมูล Backtest", list(COINS), index=list(COINS).index(coin), key="v5_bt_coin")
    use_okx = st.checkbox("ใช้ข้อมูล OKX ที่โหลดไว้ (ถ้าไม่อัปโหลด CSV)", value=True)
    raw = None
    if uploaded is not None:
        try:
            raw = normalize_ohlcv(pd.read_csv(uploaded))
        except Exception as exc:
            st.error(f"อ่าน CSV ไม่สำเร็จ: {exc}")
    elif use_okx and f"v5_m15_{bt_coin}" in st.session_state:
        raw = st.session_state[f"v5_m15_{bt_coin}"].copy()
    if raw is not None:
        hourly = make_hourly_from_15m(raw)
        sig_bt = build_signals(raw, hourly)
        split = int(len(sig_bt)*0.70)
        train_sig = sig_bt.iloc[:split].reset_index(drop=True)
        oos_sig = sig_bt.iloc[split:].reset_index(drop=True)
        # Do not carry a signal formed in the training segment into a fresh OOS account.
        if not oos_sig.empty:
            oos_sig.loc[0, "signal"] = 0
        train_tr, train_eq, _ = run_backtest(train_sig, initial_cash, fee_pct, slippage_pct,
                                             risk_pct, rr, max_exposure, bt_coin)
        oos_tr, oos_eq, _ = run_backtest(oos_sig, initial_cash, fee_pct, slippage_pct,
                                         risk_pct, rr, max_exposure, bt_coin)
        all_tr, all_eq, _ = run_backtest(sig_bt, initial_cash, fee_pct, slippage_pct,
                                         risk_pct, rr, max_exposure, bt_coin)
        st.caption(f"{len(raw):,} แท่ง 15m | Train 70% ({len(train_sig):,}) / OOS 30% ({len(oos_sig):,}) | "
                   f"ช่วง {raw.timestamp.iloc[0]} ถึง {raw.timestamp.iloc[-1]} UTC")
        st.markdown("**Train 70%**")
        show_metrics(calc_metrics(train_tr, train_eq, initial_cash))
        st.markdown("**Out-of-sample 30% — เริ่มต้นทุนจำลองใหม่ ไม่ถือสถานะข้ามช่วง**")
        show_metrics(calc_metrics(oos_tr, oos_eq, initial_cash))
        st.markdown("**ทั้งช่วง (ข้อมูลอ้างอิง)**")
        show_metrics(calc_metrics(all_tr, all_eq, initial_cash))
        if not all_eq.empty:
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=all_eq.timestamp, y=all_eq.equity, name="Equity"))
            fig.add_vline(x=sig_bt.timestamp.iloc[split], line_dash="dash", annotation_text="OOS begins")
            fig.update_layout(height=360, title="Equity Curve — Train / OOS")
            st.plotly_chart(fig, use_container_width=True)
        st.markdown("**รายการ Backtest ทั้งช่วง**")
        st.dataframe(all_tr, use_container_width=True, hide_index=True)
        st.download_button("ดาวน์โหลด Backtest CSV", all_tr.to_csv(index=False).encode("utf-8-sig"),
                           file_name=f"{bt_coin.lower()}_v5_backtest.csv", mime="text/csv")
        st.caption("สมมติฐาน: สัญญาณแท่งปิดเข้าแท่งถัดไป; SL/TP ชนแท่งเดียวกันนับ SL ก่อน; หัก fee/slippage สองขา")
    else:
        st.info("โหลดข้อมูล OKX ในแท็บตลาดและสัญญาณ หรืออัปโหลด CSV 15m อย่างน้อย 250 แท่ง")

with tabs[2]:
    st.subheader("Paper Trading — จำลองเท่านั้น")
    st.caption("ไม่มีการส่งคำสั่งไป OKX | สถานะเก็บใน Streamlit session; ดาวน์โหลดบันทึกไว้เพื่อเก็บถาวร")
    if "v5_cash" not in st.session_state:
        st.session_state.v5_cash = float(initial_cash)
        st.session_state.v5_positions = []
        st.session_state.v5_log = []
    p1,p2,p3 = st.columns(3)
    p1.metric("เงินสดจำลอง", f"{st.session_state.v5_cash:,.2f} USDT")
    p2.metric("สถานะเปิด", str(len(st.session_state.v5_positions)))
    p3.metric("รายการปิดแล้ว", str(len(st.session_state.v5_log)))
    available = st.session_state.get(f"v5_sig_{coin}")
    if available is not None:
        latest = available.iloc[-1]
        st.write(f"{coin}: **{latest.signal_label}** | Close {latest.close:,.8f} | ATR {latest.atr:,.8f}")
        if st.button("เปิด Paper ตามสัญญาณล่าสุด", type="primary"):
            side = int(latest.signal)
            if side == 0 or pd.isna(latest.atr) or latest.atr <= 0:
                st.warning("สัญญาณล่าสุดเป็น WAIT จึงไม่เปิดสถานะ")
            elif any(p["coin"] == coin for p in st.session_state.v5_positions):
                st.warning("มีสถานะของเหรียญนี้เปิดอยู่แล้ว")
            else:
                entry = float(latest.close)
                dist = float(latest.atr)*1.5
                risk_cash = st.session_state.v5_cash*risk_pct/100
                qty_risk = risk_cash/dist
                qty_cap = st.session_state.v5_cash*(max_exposure/100)/entry
                qty = min(qty_risk, qty_cap)
                notional_open = sum(x["entry"]*x["qty"] for x in st.session_state.v5_positions)
                entry_fee = entry*qty*fee_pct/100
                if qty <= 0 or not np.isfinite(qty):
                    st.error("ไม่สามารถคำนวณขนาดสถานะได้")
                elif notional_open + entry*qty > st.session_state.v5_cash*(max_exposure/100):
                    st.error("มูลค่าสถานะรวมเกิน Exposure Limit")
                elif entry_fee >= st.session_state.v5_cash:
                    st.error("เงินสดจำลองไม่พอสำหรับค่าธรรมเนียม")
                else:
                    st.session_state.v5_cash -= entry_fee
                    st.session_state.v5_positions.append({
                        "coin":coin, "side":"LONG" if side==1 else "SHORT", "direction":side,
                        "entry":entry, "stop":entry-side*dist, "target":entry+side*dist*rr,
                        "qty":qty, "opened":datetime.now(timezone.utc).isoformat(),
                        "entry_fee":entry_fee
                    })
                    st.success("เปิดสถานะจำลองจากสัญญาณล่าสุดแล้ว")
                    st.rerun()
    else:
        st.info("โหลดข้อมูลและสัญญาณของเหรียญในแท็บแรกก่อน")
    if st.session_state.v5_positions:
        st.markdown("**สถานะเปิด**")
        for i, p in enumerate(st.session_state.v5_positions):
            st.write(f"{p['coin']} {p['side']} | Entry {p['entry']:.8f} | SL {p['stop']:.8f} | "
                     f"TP {p['target']:.8f} | Qty {p['qty']:.8f}")
            close_price = st.number_input(f"ราคาปิดจำลอง — {p['coin']}", min_value=0.00000001,
                                          value=float(available.iloc[-1].close) if available is not None and p["coin"]==coin else float(p["entry"]),
                                          format="%.8f", key=f"v5_px_{i}")
            if st.button(f"ปิดสถานะ {p['coin']}", key=f"v5_close_{i}"):
                gross = (close_price-p["entry"])*p["qty"]*p["direction"]
                exit_fee = close_price*p["qty"]*fee_pct/100
                slip_cost = (p["entry"]+close_price)*p["qty"]*slippage_pct/100
                net = gross-p["entry_fee"]-exit_fee-slip_cost
                st.session_state.v5_cash += gross-exit_fee-slip_cost
                st.session_state.v5_log.append({**p, "exit":float(close_price), "pnl_gross":gross,
                    "exit_fee":exit_fee, "slippage_cost":slip_cost, "pnl_net":net,
                    "closed":datetime.now(timezone.utc).isoformat()})
                st.session_state.v5_positions.pop(i)
                st.success(f"ปิดสถานะจำลองแล้ว | PnL สุทธิ {net:,.4f} USDT")
                st.rerun()
    if st.session_state.v5_log:
        logdf = pd.DataFrame(st.session_state.v5_log)
        st.markdown("**ประวัติ Paper Trading**")
        st.dataframe(logdf, use_container_width=True, hide_index=True)
        st.download_button("ดาวน์โหลดประวัติ Paper Trading",
                           logdf.to_csv(index=False).encode("utf-8-sig"),
                           file_name="v5_paper_trading.csv", mime="text/csv")
    if st.button("รีเซ็ตบัญชี Paper Trading"):
        st.session_state.v5_cash = float(initial_cash)
        st.session_state.v5_positions = []
        st.session_state.v5_log = []
        st.rerun()

with tabs[3]:
    st.subheader("คู่มือ V5")
    st.markdown("""
### Balanced Strategy B — Adaptive Rule-based (V5 execution corrections)
- **1H trend:** EMA50/EMA200 และราคาปิดแท่ง 1H ที่สมบูรณ์ใช้ยืนยันทิศทาง
- **15m entry:** คะแนนอย่างน้อย 5/6 จาก trend, EMA20, RSI, MACD, Volume และ ADX
- **Regime filter:** UPTREND / DOWNTREND เท่านั้น; RANGE และ MIXED เป็น WAIT
- **Risk:** Stop Loss = 1.5 ATR; Take Profit = Risk/Reward ที่ตั้งไว้
- **Position sizing:** คำนวณจาก risk ต่อรายการและจำกัด notional exposure
- **Execution model:** สัญญาณจากแท่งปิดเข้าแท่งถัดไปที่ราคาเปิดใน Backtest\n- **V5 anti-churn:** เข้าเฉพาะเมื่อสัญญาณเปลี่ยนจาก WAIT/ฝั่งตรงข้าม และพัก 4 แท่งหลังออก\n- **Intrabar sequencing:** ห้ามเปิดใหม่บนแท่งเดียวกับที่สถานะเดิมถูกปิด\n- **1H integrity:** ตัดแท่ง 1H สุดท้ายที่ยังไม่ปิดออกจากข้อมูลที่สร้างจาก CSV

### การทดสอบ
- Train 70% และ OOS 30% แยก Backtest โดยเริ่มเงินจำลองใหม่ทั้งสองช่วง
- OOS ใช้ข้อมูลเรียงตามเวลา ไม่สุ่มสลับแถว
- หากแท่งเดียวแตะทั้ง SL และ TP ให้สมมติว่า SL เกิดก่อน
- รวมค่าธรรมเนียมและ slippage ทั้งขาเข้า/ออก

### ข้อจำกัดสำคัญ
- Rule-based scoring ไม่ใช่ Machine Learning และไม่รับประกัน Win Rate หรือกำไร
- OKX public API อาจจำกัดจำนวนข้อมูลหรือไม่มีคู่ spot สำหรับบางเหรียญ; แอปจะแจ้งเมื่อดึงไม่ได้
- CSV Backtest ต้องเป็นแท่ง 15m; ระบบสร้างแท่ง 1H จากข้อมูล 15m
- Paper Trading เป็นการจำลองด้วยราคาที่ผู้ใช้ยืนยันปิดสถานะ ไม่ได้เฝ้าราคา/ปิดอัตโนมัติในพื้นหลัง
- Paper Trading ใช้ Streamlit session; session รีสตาร์ตอาจทำให้สถานะหาย ควรดาวน์โหลดประวัติ
- ไม่มี private API, API key หรือการส่งคำสั่งซื้อขายเงินจริง
""")

st.divider()
st.caption(f"AI Crypto Quant Analyst {APP_VERSION} | OKX public data | Educational simulation only")
