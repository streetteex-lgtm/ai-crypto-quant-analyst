import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import ccxt
from datetime import datetime, timezone

st.set_page_config(page_title="AI Crypto Quant Analyst V3", page_icon="📊", layout="wide")

COINS = {"BTC": "BTC/USDT", "ETH": "ETH/USDT", "PI": "PI/USDT", "HYPE": "HYPE/USDT"}
REQUIRED = ["timestamp", "open", "high", "low", "close", "volume"]

st.title("AI Crypto Quant Analyst V3")
st.caption("Balanced Strategy B | Rule-based scoring | 15m execution + confirmed 1H trend | Backtest & Paper Trading")

st.info(
    "V3 เป็นระบบวิเคราะห์ตามกฎ (Rule-based) ไม่ใช่โมเดล Machine Learning "
    "ใช้ข้อมูลสาธารณะและการจำลองเท่านั้น ไม่มีการส่งคำสั่งซื้อขายเงินจริง"
)

with st.sidebar:
    st.header("ตั้งค่าระบบ")
    coin = st.selectbox("เหรียญหลัก", list(COINS), index=0)
    limit = st.slider("จำนวนแท่ง 15m", 300, 3000, 1200, 100)
    fee_pct = st.number_input("ค่าธรรมเนียมต่อข้าง (%)", 0.0, 1.0, 0.10, 0.01)
    slippage_pct = st.number_input("Slippage ต่อข้าง (%)", 0.0, 1.0, 0.05, 0.01)
    initial_cash = st.number_input("เงินทุนจำลอง (USDT)", 100.0, 1_000_000.0, 10000.0, 500.0)
    risk_pct = st.slider("ความเสี่ยงต่อรายการ (%)", 0.25, 2.0, 0.75, 0.25)
    rr = st.slider("Risk / Reward", 1.25, 3.5, 2.0, 0.25)
    max_exposure = st.slider("วงเงินสถานะสูงสุด (% ของทุน)", 25, 100, 100, 5)
    st.caption("ค่าจำลองเริ่มต้นเท่านั้น ควรปรับตามค่าธรรมเนียมจริงของบัญชี")

@st.cache_data(ttl=180, show_spinner=False)
def fetch_market(symbol, timeframe, limit):
    ex = ccxt.okx({"enableRateLimit": True, "timeout": 20000})
    ex.load_markets()
    if symbol not in ex.markets:
        raise ValueError(f"ไม่พบคู่ {symbol} บน OKX")
    rows = ex.fetch_ohlcv(symbol, timeframe=timeframe, limit=limit)
    if not rows:
        raise ValueError(f"ไม่มีข้อมูล {timeframe} สำหรับ {symbol}")
    out = pd.DataFrame(rows, columns=REQUIRED)
    out["timestamp"] = pd.to_datetime(out["timestamp"], unit="ms", utc=True)
    out = out.drop_duplicates("timestamp").sort_values("timestamp").reset_index(drop=True)
    # Exclude the currently-forming candle to avoid using incomplete OHLCV.
    now = pd.Timestamp.now(tz="UTC")
    duration = pd.Timedelta(minutes=15 if timeframe == "15m" else 60)
    out = out[out["timestamp"] + duration <= now].reset_index(drop=True)
    if len(out) < 220:
        raise ValueError("ข้อมูลแท่งที่ปิดสมบูรณ์มีไม่พอ (ต้องการอย่างน้อย 220 แท่ง)")
    return out

def indicators(df):
    d = df.copy().sort_values("timestamp").drop_duplicates("timestamp").reset_index(drop=True)
    for n in (20, 50, 200):
        d[f"ema{n}"] = d.close.ewm(span=n, adjust=False).mean()
    delta = d.close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1/14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1/14, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    d["rsi"] = 100 - 100 / (1 + rs)
    d["rsi"] = d["rsi"].fillna(50)
    e12 = d.close.ewm(span=12, adjust=False).mean()
    e26 = d.close.ewm(span=26, adjust=False).mean()
    d["macd"] = e12 - e26
    d["macd_signal"] = d.macd.ewm(span=9, adjust=False).mean()
    prev_close = d.close.shift()
    tr = pd.concat([(d.high-d.low), (d.high-prev_close).abs(), (d.low-prev_close).abs()], axis=1).max(axis=1)
    d["atr"] = tr.ewm(alpha=1/14, adjust=False).mean()
    d["atr_pct"] = d.atr / d.close * 100
    d["vol_sma20"] = d.volume.rolling(20).mean()
    up = d.high.diff()
    down = -d.low.diff()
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
    # Shift 1H candle timestamp to its close time: only completed hourly candles are usable.
    h["timestamp"] = h.timestamp + pd.Timedelta(hours=1)
    a = pd.merge_asof(a.sort_values("timestamp"), h.sort_values("timestamp"),
                      on="timestamp", direction="backward")
    a["trend_up"] = (a.h_ema50 > a.h_ema200) & (a.h_close > a.h_ema200)
    a["trend_down"] = (a.h_ema50 < a.h_ema200) & (a.h_close < a.h_ema200)
    a["regime"] = np.select(
        [a.trend_up & (a.adx >= 18), a.trend_down & (a.adx >= 18), a.adx < 16],
        ["UPTREND", "DOWNTREND", "RANGE"], default="MIXED")
    a["vol_ok"] = a.volume > a.vol_sma20
    # Balanced setup: trend alignment, pullback/reclaim, momentum, volume and ADX.
    a["long_score"] = (
        a.trend_up.astype(int)
        + (a.close > a.ema20).astype(int)
        + ((a.rsi >= 50) & (a.rsi <= 68)).astype(int)
        + (a.macd > a.macd_signal).astype(int)
        + a.vol_ok.astype(int)
        + (a.adx >= 18).astype(int)
    )
    a["short_score"] = (
        a.trend_down.astype(int)
        + (a.close < a.ema20).astype(int)
        + ((a.rsi >= 32) & (a.rsi <= 50)).astype(int)
        + (a.macd < a.macd_signal).astype(int)
        + a.vol_ok.astype(int)
        + (a.adx >= 18).astype(int)
    )
    a["signal"] = np.select(
        [(a.long_score >= 5) & a.trend_up & (a.adx >= 18),
         (a.short_score >= 5) & a.trend_down & (a.adx >= 18)],
        [1, -1], default=0)
    a["signal_label"] = np.select([a.signal == 1, a.signal == -1],
                                   ["BUY / LONG", "SELL / SHORT"], default="WAIT")
    return a

def calc_metrics(trades, equity, starting_cash):
    final = float(equity.equity.iloc[-1]) if not equity.empty else float(starting_cash)
    ret = (final / starting_cash - 1) * 100 if starting_cash else 0
    if trades.empty:
        return {"Return %": ret, "Win Rate %": 0.0, "Profit Factor": 0.0,
                "Max DD %": float(equity.drawdown_pct.min()) if not equity.empty else 0.0,
                "Trades": 0, "Expectancy (USDT)": 0.0}
    wins = trades.loc[trades.pnl_net > 0, "pnl_net"]
    losses = trades.loc[trades.pnl_net < 0, "pnl_net"]
    pf = wins.sum() / abs(losses.sum()) if losses.sum() < 0 else (float("inf") if wins.sum() > 0 else 0.0)
    dd = float(equity.drawdown_pct.min()) if not equity.empty else 0.0
    return {"Return %": ret, "Win Rate %": float((trades.pnl_net > 0).mean() * 100),
            "Profit Factor": float(pf), "Max DD %": dd, "Trades": int(len(trades)),
            "Expectancy (USDT)": float(trades.pnl_net.mean())}

coin_for_bt = "UNKNOWN"

def run_backtest(sig, cash, fee_pct, slip_pct, risk_pct, rr, max_exposure_pct, symbol=None):
    global coin_for_bt
    coin_for_bt = symbol or coin_for_bt
    cash = float(cash)
    fee, slip = fee_pct/100, slip_pct/100
    equity_rows, trades = [], []
    pos = None
    peak = cash
    for i in range(1, len(sig)):
        row, prev = sig.iloc[i], sig.iloc[i-1]
        ts = row.timestamp
        if pos is not None:
            stop_hit = (row.low <= pos["stop"]) if pos["side"] == 1 else (row.high >= pos["stop"])
            target_hit = (row.high >= pos["target"]) if pos["side"] == 1 else (row.low <= pos["target"])
            # Conservative intrabar assumption: if SL and TP both hit, count the stop first.
            exit_raw, reason = (pos["stop"], "Stop Loss") if stop_hit else ((pos["target"], "Take Profit") if target_hit else (None, None))
            if exit_raw is not None:
                exit_fill = exit_raw * (1-slip if pos["side"] == 1 else 1+slip)
                gross = (exit_fill-pos["entry"]) * pos["qty"] * pos["side"]
                exit_fee = abs(exit_fill*pos["qty"]) * fee
                net = gross - exit_fee
                cash += net
                trades.append({"coin":pos["coin"], "entry_time":pos["time"], "exit_time":ts,
                               "side":"LONG" if pos["side"] == 1 else "SHORT",
                               "entry":pos["entry"], "exit":exit_fill, "qty":pos["qty"],
                               "pnl_net":net-pos["entry_fee"], "reason":reason,
                               "entry_fee":pos["entry_fee"], "exit_fee":exit_fee})
                pos = None
        if pos is None and int(prev.signal) != 0 and pd.notna(prev.atr) and prev.atr > 0:
            side = int(prev.signal)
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
                pos = {"coin":coin_for_bt, "side":side, "entry":entry,
                       "stop":entry-side*stop_dist, "target":entry+side*stop_dist*rr,
                       "qty":qty, "time":ts, "entry_fee":entry_fee}
        unrealized = 0.0
        if pos is not None:
            unrealized = (float(row.close)-pos["entry"]) * pos["qty"] * pos["side"]
        marked = cash + unrealized
        peak = max(peak, marked)
        equity_rows.append({"timestamp":ts, "equity":marked, "drawdown_pct":(marked/peak-1)*100 if peak else 0})
    if pos is not None and len(sig):
        last = sig.iloc[-1]
        px = float(last.close) * (1-slip if pos["side"] == 1 else 1+slip)
        gross = (px-pos["entry"])*pos["qty"]*pos["side"]
        exit_fee = abs(px*pos["qty"])*fee
        net = gross-exit_fee
        cash += net
        trades.append({"coin":pos["coin"], "entry_time":pos["time"], "exit_time":last.timestamp,
                       "side":"LONG" if pos["side"] == 1 else "SHORT", "entry":pos["entry"],
                       "exit":px, "qty":pos["qty"], "pnl_net":net-pos["entry_fee"],
                       "reason":"End of data", "entry_fee":pos["entry_fee"], "exit_fee":exit_fee})
        # Replace the final mark-to-market point with realized cash after exit costs.
        if equity_rows:
            peak = max(peak, cash)
            equity_rows[-1]["equity"] = cash
            equity_rows[-1]["drawdown_pct"] = (cash/peak-1)*100 if peak else 0
    return pd.DataFrame(trades), pd.DataFrame(equity_rows), cash

def make_hourly_from_15m(df):
    return (df.set_index("timestamp").resample("1h").agg(
        {"open":"first","high":"max","low":"min","close":"last","volume":"sum"})
        .dropna().reset_index())

def show_metrics(m):
    cols = st.columns(6)
    for c, (key, value) in zip(cols, m.items()):
        if isinstance(value, (int, float, np.integer, np.floating)):
            text = "∞" if np.isinf(value) else f"{value:,.2f}"
        else:
            text = str(value)
        c.metric(key, text)

tabs = st.tabs(["ตลาดและสัญญาณ", "Backtest", "Paper Trading", "คู่มือ"])

with tabs[0]:
    st.subheader("วิเคราะห์ตลาดและสัญญาณ")
    st.caption("เลือกเหรียญหลักจากแถบด้านข้าง หรือสแกนทั้ง 4 เหรียญ")
    col_a, col_b = st.columns([1, 3])
    with col_a:
        scan_all = st.button("สแกน BTC / ETH / PI / HYPE", type="primary", use_container_width=True)
        load_one = st.button(f"โหลด {coin} เท่านั้น", use_container_width=True)
    if scan_all or load_one:
        targets = list(COINS) if scan_all else [coin]
        rows = []
        progress = st.progress(0)
        for n, symbol in enumerate(targets, 1):
            try:
                d15 = fetch_market(COINS[symbol], "15m", limit)
                d1h = fetch_market(COINS[symbol], "1h", min(1000, max(250, limit//4)))
                sig = build_signals(d15, d1h)
                st.session_state[f"m15_{symbol}"] = d15
                st.session_state[f"m1h_{symbol}"] = d1h
                st.session_state[f"sig_{symbol}"] = sig
                last = sig.iloc[-1]
                rows.append({"Coin":symbol, "Signal":last.signal_label, "Regime":last.regime,
                             "Score":int(max(last.long_score,last.short_score)), "RSI":round(float(last.rsi),1),
                             "ADX":round(float(last.adx),1), "Close":float(last.close),
                             "Updated (UTC)":str(last.timestamp)})
            except Exception as exc:
                rows.append({"Coin":symbol, "Signal":"NO DATA", "Regime":"—", "Score":"—",
                             "RSI":"—", "ADX":"—", "Close":"—", "Updated (UTC)":str(exc)})
            progress.progress(n/len(targets))
        st.session_state["scan_rows"] = rows
    if "scan_rows" in st.session_state:
        st.dataframe(pd.DataFrame(st.session_state["scan_rows"]), use_container_width=True, hide_index=True)
    if f"sig_{coin}" in st.session_state:
        sig = st.session_state[f"sig_{coin}"]
        last = sig.iloc[-1]
        c1,c2,c3,c4 = st.columns(4)
        c1.metric("สัญญาณ", last.signal_label)
        c2.metric("Market Regime", last.regime)
        c3.metric("คะแนน", f"{int(max(last.long_score,last.short_score))}/6")
        c4.metric("RSI / ADX", f"{last.rsi:.1f} / {last.adx:.1f}")
        st.caption(f"{coin} | แท่ง 15m ล่าสุดที่ปิดแล้ว: {last.timestamp} UTC | ราคา {last.close:,.6f}")
        fig = go.Figure()
        fig.add_trace(go.Candlestick(x=sig.timestamp, open=sig.open, high=sig.high, low=sig.low, close=sig.close, name="15m"))
        fig.add_trace(go.Scatter(x=sig.timestamp, y=sig.ema20, name="EMA 20"))
        fig.add_trace(go.Scatter(x=sig.timestamp, y=sig.ema50, name="EMA 50"))
        fig.update_layout(height=520, xaxis_rangeslider_visible=False)
        st.plotly_chart(fig, use_container_width=True)
        st.dataframe(sig[["timestamp","close","ema20","ema50","rsi","macd","adx","regime","long_score","short_score","signal_label"]].tail(25),
                     use_container_width=True, hide_index=True)
    else:
        st.warning("กดโหลดข้อมูลหรือสแกนตลาดก่อน")

with tabs[1]:
    st.subheader("Backtest — Balanced Strategy B")
    st.write("กฎ: 1H EMA50/200 ยืนยันทิศทาง + 15m คะแนนอย่างน้อย 5/6 + ADX ≥ 18; SL 1.5 ATR; TP ตาม Risk/Reward")
    uploaded = st.file_uploader("อัปโหลด CSV OHLCV (timestamp, open, high, low, close, volume)", type=["csv"], key="v3_csv")
    bt_coin = st.selectbox("เหรียญของข้อมูล Backtest", list(COINS), index=list(COINS).index(coin), key="bt_coin")
    if uploaded is not None:
        try:
            raw = pd.read_csv(uploaded)
            missing = set(REQUIRED)-set(raw.columns)
            if missing:
                st.error(f"CSV ขาดคอลัมน์: {', '.join(sorted(missing))}")
                raw = None
            else:
                raw["timestamp"] = pd.to_datetime(raw.timestamp, utc=True, errors="coerce")
                for col in ["open","high","low","close","volume"]:
                    raw[col] = pd.to_numeric(raw[col], errors="coerce")
                raw = raw.dropna(subset=REQUIRED).sort_values("timestamp").drop_duplicates("timestamp")
                raw = raw[raw.close > 0]
        except Exception as exc:
            st.error(f"อ่าน CSV ไม่สำเร็จ: {exc}")
            raw = None
    elif f"m15_{bt_coin}" in st.session_state:
        raw = st.session_state[f"m15_{bt_coin}"].copy()
    else:
        raw = None
    if raw is not None and len(raw) >= 250:
        hourly = make_hourly_from_15m(raw)
        sig_bt = build_signals(raw, hourly)
        split = int(len(sig_bt)*0.70)
        trades, equity, final_cash = run_backtest(sig_bt, initial_cash, fee_pct, slippage_pct,
                                                   risk_pct, rr, max_exposure, bt_coin)
        # Out-of-sample summary uses trades entered in the final 30% only.
        split_time = sig_bt.timestamp.iloc[split]
        oos_trades = trades[trades.entry_time >= split_time].copy() if not trades.empty else trades.copy()
        oos_eq = equity[equity.timestamp >= split_time].copy() if not equity.empty else equity.copy()
        st.caption(f"ข้อมูล {len(raw):,} แท่ง | Train 70% / Out-of-sample 30% | จุดแบ่ง {split_time} UTC")
        st.markdown("**ผลรวมทั้งช่วง**")
        show_metrics(calc_metrics(trades, equity, initial_cash))
        st.markdown("**ผลเฉพาะ Out-of-sample (30% ท้าย)**")
        oos_start = float(equity.loc[equity.timestamp < split_time, "equity"].iloc[-1]) if not equity.empty and (equity.timestamp < split_time).any() else initial_cash
        if not oos_eq.empty:
            oos_eq = oos_eq.copy()
            oos_eq["equity"] = oos_eq["equity"] / max(oos_start,1e-9) * initial_cash
            oos_eq["drawdown_pct"] = (oos_eq.equity / oos_eq.equity.cummax()-1)*100
        show_metrics(calc_metrics(oos_trades, oos_eq, initial_cash))
        if not equity.empty:
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=equity.timestamp, y=equity.equity, name="Equity"))
            fig.add_vline(x=split_time, line_dash="dash", annotation_text="OOS begins")
            fig.update_layout(height=360, title="Equity Curve — Train / OOS")
            st.plotly_chart(fig, use_container_width=True)
        st.markdown("**รายการซื้อขายจำลอง**")
        st.dataframe(trades, use_container_width=True, hide_index=True)
        st.download_button("ดาวน์โหลด Backtest CSV", trades.to_csv(index=False).encode("utf-8-sig"),
                           file_name=f"{bt_coin.lower()}_v3_backtest.csv", mime="text/csv")
        st.caption("ข้อควรระวัง: CSV 15m สร้างแท่ง 1H ด้วย resample; การชน SL/TP ในแท่งเดียวกันนับ SL ก่อน; ผลจำลองไม่รับประกันอนาคต")
    elif raw is not None:
        st.warning("ข้อมูลน้อยเกินไป ควรมีอย่างน้อย 250 แท่ง 15m")
    else:
        st.info("โหลดข้อมูลเหรียญจากแท็บตลาดและสัญญาณ หรืออัปโหลด CSV เพื่อเริ่ม Backtest")

with tabs[2]:
    st.subheader("Paper Trading — จำลองเท่านั้น")
    st.caption("ไม่มี private API และไม่มีคำสั่งซื้อขายเงินจริง | ข้อมูลสถานะเก็บใน Session ของ Streamlit")
    if "v3_paper_cash" not in st.session_state:
        st.session_state.v3_paper_cash = float(initial_cash)
        st.session_state.v3_positions = []
        st.session_state.v3_log = []
    p1,p2,p3 = st.columns(3)
    p1.metric("เงินสดจำลอง", f"{st.session_state.v3_paper_cash:,.2f} USDT")
    p2.metric("สถานะเปิด", str(len(st.session_state.v3_positions)))
    p3.metric("ปิดสถานะแล้ว", str(len(st.session_state.v3_log)))
    available_sig = st.session_state.get(f"sig_{coin}")
    if available_sig is not None:
        latest = available_sig.iloc[-1]
        st.write(f"สัญญาณ {coin}: **{latest.signal_label}** | ราคาปิดแท่งล่าสุด {latest.close:,.6f}")
    with st.form("v3_paper_open"):
        st.markdown("**เปิดสถานะจำลอง**")
        p_coin = st.selectbox("เหรียญ", list(COINS), index=list(COINS).index(coin))
        p_side = st.selectbox("ทิศทาง", ["LONG","SHORT"])
        default_price = float(available_sig.iloc[-1].close) if available_sig is not None else 100.0
        p_entry = st.number_input("ราคาเข้า (USDT)", min_value=0.000001, value=max(default_price,0.000001), format="%.8f")
        p_stop = st.number_input("Stop Loss", min_value=0.000001, value=max(default_price*0.985,0.000001), format="%.8f")
        p_target = st.number_input("Take Profit", min_value=0.000001, value=max(default_price*1.03,0.000001), format="%.8f")
        p_qty = st.number_input("จำนวนเหรียญ", min_value=0.000001, value=0.001, format="%.8f")
        opened = st.form_submit_button("เปิดสถานะ Paper")
        if opened:
            valid = (p_side=="LONG" and p_stop<p_entry<p_target) or (p_side=="SHORT" and p_target<p_entry<p_stop)
            notional = p_entry*p_qty
            if not valid:
                st.error("ลำดับราคาต้องถูกต้อง: LONG คือ SL < Entry < TP; SHORT คือ TP < Entry < SL")
            elif (sum(x["entry"]*x["qty"] for x in st.session_state.v3_positions) + notional
                  > st.session_state.v3_paper_cash * max_exposure/100):
                st.error("มูลค่าสถานะรวมเกินวงเงินจำลองตาม Exposure Limit")
            else:
                st.session_state.v3_positions.append({"coin":p_coin,"side":p_side,"entry":float(p_entry),
                    "stop":float(p_stop),"target":float(p_target),"qty":float(p_qty),
                    "opened":datetime.now(timezone.utc).isoformat()})
                st.success("เปิดสถานะจำลองแล้ว")
    if st.session_state.v3_positions:
        st.markdown("**สถานะที่เปิดอยู่**")
        for idx, p in enumerate(st.session_state.v3_positions):
            c1,c2,c3 = st.columns([2,2,1])
            c1.write(f"{p['coin']} {p['side']} | Entry {p['entry']:,.6f}")
            c2.write(f"SL {p['stop']:,.6f} | TP {p['target']:,.6f} | Qty {p['qty']:,.6f}")
            if c3.button("ปิด", key=f"close_v3_{idx}"):
                st.session_state.v3_close_idx = idx
        if "v3_close_idx" in st.session_state:
            idx = st.session_state.pop("v3_close_idx")
            if idx < len(st.session_state.v3_positions):
                p = st.session_state.v3_positions[idx]
                st.session_state.v3_closing = p
                st.session_state.v3_positions.pop(idx)
        if "v3_closing" in st.session_state:
            p = st.session_state.v3_closing
            with st.form("v3_close_form"):
                px = st.number_input("ราคาปิดจำลอง", min_value=0.000001, value=float(p["entry"]), format="%.8f")
                confirm = st.form_submit_button("ยืนยันปิดสถานะ")
                if confirm:
                    direction = 1 if p["side"]=="LONG" else -1
                    gross = (px-p["entry"])*p["qty"]*direction
                    fees = (p["entry"]+px)*p["qty"]*fee_pct/100
                    net = gross-fees
                    st.session_state.v3_paper_cash += net
                    st.session_state.v3_log.append({**p,"exit":float(px),"pnl_gross":gross,
                        "fees":fees,"pnl_net":net,"closed":datetime.now(timezone.utc).isoformat()})
                    del st.session_state.v3_closing
                    st.success(f"ปิดสถานะจำลองแล้ว | PnL สุทธิ {net:,.4f} USDT")
                    st.rerun()
    if st.session_state.v3_log:
        logdf = pd.DataFrame(st.session_state.v3_log)
        st.markdown("**ประวัติ Paper Trading**")
        st.dataframe(logdf, use_container_width=True, hide_index=True)
        st.download_button("ดาวน์โหลดประวัติ Paper Trading", logdf.to_csv(index=False).encode("utf-8-sig"),
                           file_name="v3_paper_trading.csv", mime="text/csv")
    if st.button("รีเซ็ตบัญชี Paper Trading"):
        st.session_state.v3_paper_cash = float(initial_cash)
        st.session_state.v3_positions = []
        st.session_state.v3_log = []
        st.session_state.pop("v3_closing", None)
        st.rerun()

with tabs[3]:
    st.subheader("คู่มือและข้อจำกัด")
    st.markdown("""
**กฎ Balanced Strategy B**
- 1H: EMA50/EMA200 และราคาปิดแท่ง 1H ที่สมบูรณ์ใช้ยืนยันทิศทาง
- 15m: คะแนน 5 ใน 6 เงื่อนไข (แนวโน้ม, EMA20, RSI, MACD, Volume, ADX)
- Market regime: UPTREND / DOWNTREND / RANGE / MIXED
- เข้า ณ ราคาเปิดแท่ง 15m ถัดไปหลังสัญญาณปิดแท่ง
- Stop Loss = 1.5 ATR; Take Profit = Risk/Reward ที่ตั้งไว้
- ขนาดสถานะอิงความเสี่ยงที่กำหนดและจำกัด notional exposure

**ข้อจำกัด**
- สัญญาณเป็น Rule-based ไม่ใช่ AI/ML ที่ฝึกจากข้อมูล
- ข้อมูลสดดึงจาก public OHLCV ของ OKX; คู่เหรียญอาจไม่มีให้บริการทุกตัว
- Backtest จาก CSV ใช้ข้อมูล 15m และสร้าง 1H ด้วย resampling
- OOS 30% เป็นการประเมินแยกช่วงเวลา ไม่ใช่การรับประกันผล
- Paper Trading ใช้ Streamlit session; รีสตาร์ตแอปอาจทำให้ข้อมูลหาย ควรดาวน์โหลดบันทึก
- ไม่มีการส่งคำสั่งซื้อขายเงินจริงและไม่ใช่คำแนะนำการลงทุน
""")

st.divider()
st.caption("AI Crypto Quant Analyst V3 | Educational research & simulation only")
