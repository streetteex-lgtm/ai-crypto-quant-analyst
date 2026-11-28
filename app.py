from datetime import datetime, timezone

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import strategy as S

try:
    import ccxt
except Exception:  # pragma: no cover - ccxt only needed for live OKX download
    ccxt = None

APP_VERSION = "V7.0"
COINS = {
    "BTC": ["BTC/USDT:USDT", "BTC/USDT"],
    "ETH": ["ETH/USDT:USDT", "ETH/USDT"],
    "PI": ["PI/USDT:USDT", "PI/USDT"],
    "HYPE": ["HYPE/USDT:USDT", "HYPE/USDT"],
}
TF_MIN = {"4h": 240, "1d": 1440}

st.set_page_config(page_title="AI Crypto Quant Analyst V7", page_icon="📊", layout="wide")
st.title("AI Crypto Quant Analyst V7 — Trend Following")
st.caption("Futures-style simulation only | OKX public OHLCV | 4H/1D Donchian breakout + ATR trailing stop | Walk-forward validation")
st.info("V7 เป็นเครื่องมือศึกษาและจำลองเท่านั้น ไม่มี API key และไม่ส่งคำสั่งซื้อขายจริง ผล backtest ไม่รับประกันกำไรในอนาคต")

# --------------------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("ตั้งค่า")
    coin = st.selectbox("เหรียญหลัก", list(COINS), index=0)
    tf = st.selectbox("กรอบเวลากลยุทธ์", list(TF_MIN), index=0,
                      help="งานวิจัยพบว่ากรอบเวลาสั้นกว่า 1H มักไม่คุ้มต้นทุน ค่าเริ่มต้น 4H")
    history_days = st.selectbox("ข้อมูลย้อนหลัง (OKX)", [365, 730, 1095], index=1, format_func=lambda x: f"{x} วัน")
    initial_cash = st.number_input("เงินทุนจำลอง (USDT)", 100.0, 1_000_000.0, 10000.0, 500.0)
    st.subheader("กลยุทธ์")
    d_entry, d_exit = (30, 15) if tf == "4h" else (20, 10)
    entry_n = st.number_input("Donchian entry (แท่ง)", 5, 200, d_entry, 5, key=f"entry_{tf}")
    exit_n = st.number_input("Donchian exit (แท่ง)", 3, 100, d_exit, 1, key=f"exit_{tf}")
    atr_mult = st.slider("Stop / Trailing (× ATR)", 1.5, 6.0, 3.0, 0.5)
    ema_slow = st.number_input("EMA ตัวกรองแนวโน้ม", 50, 400, 200, 10)
    adx_min = st.slider("ADX ขั้นต่ำ (0 = ปิด)", 0, 30, 0, 1)
    allow_short = st.checkbox("อนุญาต Short (เฉพาะตลาดขาลง)", value=True)
    st.subheader("ความเสี่ยงและต้นทุน")
    risk_pct = st.slider("ความเสี่ยงต่อรายการ (% Equity)", 0.25, 2.0, 1.0, 0.25)
    leverage = st.select_slider("Leverage สูงสุด", options=[1.0, 1.5, 2.0, 3.0], value=2.0)
    margin_cap_pct = st.slider("Initial margin cap (% Equity)", 10, 60, 35, 5)
    fee_pct = st.number_input("ค่าธรรมเนียมต่อข้าง (%)", 0.0, 1.0, 0.05, 0.01)
    slippage_pct = st.number_input("Slippage ต่อข้าง (%)", 0.0, 1.0, 0.03, 0.01)
    funding_bps = st.number_input("Funding ต่อ 8 ชม. (bps; บวก = Long จ่าย)", -100.0, 100.0, 1.0, 0.5)
    st.caption("Funding เป็นสมมติฐาน ไม่ใช่อัตราจริงย้อนหลังจาก OKX")

P = S.Params(entry_n=int(entry_n), exit_n=int(exit_n), atr_mult=float(atr_mult), ema_slow=int(ema_slow),
             ema_fast=max(10, int(ema_slow) // 4), adx_min=float(adx_min), allow_short=bool(allow_short),
             risk_pct=float(risk_pct), leverage=float(leverage), margin_cap_pct=float(margin_cap_pct),
             fee_pct=float(fee_pct), slip_pct=float(slippage_pct), funding_8h_bps=float(funding_bps))
BARS_PER_DAY = 1440 / TF_MIN[tf]


# --------------------------------------------------------------------------- data
@st.cache_data(ttl=900, show_spinner=False)
def fetch_okx_1h(coin_name, days):
    if ccxt is None:
        raise RuntimeError("ไม่ได้ติดตั้ง ccxt")
    ex = ccxt.okx({"enableRateLimit": True, "timeout": 30000})
    markets = ex.load_markets()
    symbol = next((s for s in COINS[coin_name] if s in markets and markets[s].get("active", True)), None)
    if symbol is None:
        raise ValueError(f"ไม่พบคู่ตลาดสำหรับ {coin_name} บน OKX")
    tf_ms, now_ms = 3_600_000, ex.milliseconds()
    since, rows = now_ms - int(days * 86_400_000), {}
    for _ in range(int(days * 24 / 90) + 60):  # history endpoint returns <= 100 bars per request
        batch = ex.fetch_ohlcv(symbol, timeframe="1h", since=since, limit=100)
        if not batch:
            break
        fresh = [r for r in batch if r[0] not in rows]
        rows.update({r[0]: r for r in batch})
        newest = max(r[0] for r in batch)
        if not fresh or newest + tf_ms >= now_ms:
            break
        since = newest + tf_ms
    if not rows:
        raise ValueError(f"OKX ไม่ส่งข้อมูล 1H สำหรับ {symbol}")
    d = pd.DataFrame(sorted(rows.values()), columns=S.REQUIRED)
    d["timestamp"] = pd.to_datetime(d.timestamp, unit="ms", utc=True)
    d = d[d.timestamp + pd.Timedelta(hours=1) <= pd.Timestamp.now(tz="UTC")]
    return S.normalize_ohlcv(d, min_rows=500), symbol


def get_bars(name):
    raw = st.session_state.get(f"v7_raw_{name}")
    if raw is None:
        return None
    return S.resample_complete(raw, TF_MIN[tf])


def need_days_ok(bars):
    return len(bars) / BARS_PER_DAY


tabs = st.tabs(["ตลาดและสัญญาณ", "Backtest", "Paper Trading", "คู่มือ V7"])

# --------------------------------------------------------------------------- tab 1: scanner
with tabs[0]:
    st.subheader("Market Scanner (แท่งที่ปิดแล้วเท่านั้น)")
    st.caption("สัญญาณจากแท่งที่ปิดล่าสุด หมายถึงเข้าที่ราคาเปิดของแท่งถัดไป ไม่ใช่ราคาปัจจุบัน")
    b1, b2 = st.columns([1, 3])
    with b1:
        scan_all = st.button("โหลดและสแกนทั้ง 4 เหรียญ", type="primary", use_container_width=True)
        load_one = st.button(f"โหลด {coin}", use_container_width=True)
    if scan_all or load_one:
        rows, targets = [], (list(COINS) if scan_all else [coin])
        prog = st.progress(0)
        for k, name in enumerate(targets, 1):
            try:
                raw, symbol = fetch_okx_1h(name, history_days)
                st.session_state[f"v7_raw_{name}"] = raw
                st.session_state[f"v7_sym_{name}"] = symbol
            except Exception as e:
                rows.append({"Coin": name, "Signal": "NO DATA", "Note": str(e)})
            prog.progress(k / len(targets))
    rows = []
    for name in COINS:
        bars = get_bars(name)
        if bars is None or len(bars) < P.ema_slow + 50:
            continue
        s = S.add_signals(bars, P)
        last = s.iloc[-1]
        rows.append({"Coin": name, "Instrument": st.session_state.get(f"v7_sym_{name}", "CSV"),
                     "Signal": last.signal_label, "Regime": last.regime,
                     "Close": float(last.close),
                     "ระยะถึงจุด breakout สูง %": float((last.don_hi / last.close - 1) * 100),
                     "ระยะถึงจุด breakout ต่ำ %": float((last.close / last.don_lo - 1) * 100),
                     "ATR %": float(last.atr / last.close * 100), "ADX": float(last.adx),
                     "Stop ถ้าเข้าตอนนี้ (Long)": float(last.close - last.atr * P.atr_mult),
                     "Stop ถ้าเข้าตอนนี้ (Short)": float(last.close + last.atr * P.atr_mult),
                     "Bar open UTC": str(last.timestamp)})
    if rows:
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
    else:
        st.info("กดโหลดข้อมูลก่อน (หรืออัปโหลด CSV ในแท็บ Backtest)")
    bars = get_bars(coin)
    if bars is not None and len(bars) > P.ema_slow + 50:
        s = S.add_signals(bars, P).tail(400)
        fig = go.Figure()
        fig.add_trace(go.Candlestick(x=s.timestamp, open=s.open, high=s.high, low=s.low, close=s.close, name=tf))
        fig.add_trace(go.Scatter(x=s.timestamp, y=s.ema_slow, name=f"EMA{P.ema_slow}"))
        fig.add_trace(go.Scatter(x=s.timestamp, y=s.don_hi, name="Donchian สูง", line=dict(dash="dot")))
        fig.add_trace(go.Scatter(x=s.timestamp, y=s.don_lo, name="Donchian ต่ำ", line=dict(dash="dot")))
        fig.update_layout(height=460, xaxis_rangeslider_visible=False, title=f"{coin} {tf}")
        st.plotly_chart(fig, use_container_width=True)

# --------------------------------------------------------------------------- tab 2: backtest
def show_metrics(m, keys=("Return %", "CAGR %", "Sharpe", "Max DD %", "Trades", "Win Rate %",
                          "Profit Factor", "Avg R", "SQN", "Payoff", "Fees+Funding USDT")):
    cols = st.columns(6)
    for n, k in enumerate(keys):
        v = m[k]
        cols[n % 6].metric(k, "—" if v is None or (isinstance(v, float) and np.isnan(v)) else ("∞" if np.isinf(v) else f"{v:,.2f}"))


with tabs[1]:
    st.subheader("Backtest — Trend Following (ไม่มีเป้ากำไรตายตัว ปล่อยกำไรวิ่งด้วย trailing stop)")
    up = st.file_uploader("อัปโหลด CSV OHLCV (timestamp, open, high, low, close, volume) กรอบเวลา ≤ กรอบกลยุทธ์", type=["csv"], key="v7_csv")
    bt_coin = st.selectbox("เหรียญของข้อมูล", list(COINS), index=list(COINS).index(coin), key="v7_bt_coin")
    if up is not None:
        try:
            st.session_state[f"v7_raw_{bt_coin}"] = S.normalize_ohlcv(pd.read_csv(up), min_rows=300)
            st.session_state[f"v7_sym_{bt_coin}"] = "CSV"
        except Exception as e:
            st.error(f"อ่าน CSV ไม่สำเร็จ: {e}")
    try:
        bars = get_bars(bt_coin)
    except Exception as e:
        bars = None
        st.error(f"สร้างแท่ง {tf} ไม่สำเร็จ: {e}")
    if bars is None:
        st.info("โหลดข้อมูลจากแท็บแรก หรืออัปโหลด CSV")
    elif len(bars) < P.ema_slow + 100:
        st.error(f"มีแท่ง {tf} ที่สมบูรณ์เพียง {len(bars)} แท่ง ต้องอย่างน้อย {P.ema_slow + 100}")
    else:
        days = need_days_ok(bars)
        st.caption(f"{len(bars):,} แท่ง {tf} (~{days:,.0f} วัน) | {bars.timestamp.iloc[0]} → {bars.timestamp.iloc[-1]} UTC")
        if days < 500:
            st.warning("ข้อมูลน้อยกว่า ~2 ปี ผลที่ได้สะท้อนตลาดช่วงเดียว ไม่ควรใช้ตัดสินใจ แนะนำ 2–3 ปีที่มีทั้งขาขึ้นและขาลง")
        d = S.add_signals(bars, P)
        tr, eq, _ = S.backtest(d, P, capital=initial_cash, coin=bt_coin)
        m = S.calc_metrics(tr, eq, initial_cash)
        st.markdown("**ผลทั้งช่วง (พารามิเตอร์คงที่ ไม่ได้ optimize)**")
        show_metrics(m)
        bh = S.buy_and_hold_pct(d)
        st.caption(f"Buy & Hold ช่วงเดียวกัน: {bh:,.2f}% — เทียบความเสี่ยงด้วย: Max DD ของกลยุทธ์ {m['Max DD %']:,.2f}%")
        if m["Trades"] < 30:
            st.warning(f"มีเพียง {m['Trades']} รายการ ตัวเลขสถิติยังไม่น่าเชื่อถือ (ควร ≥ 30–50)")
        if not eq.empty:
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=eq.timestamp, y=eq.equity, name="Strategy"))
            fig.add_trace(go.Scatter(x=d.timestamp, y=initial_cash * d.close / d.close.iloc[0], name="Buy & Hold", line=dict(dash="dot")))
            fig.update_layout(height=380, title="Equity", yaxis_type="log")
            st.plotly_chart(fig, use_container_width=True)

        st.markdown("**Cost stress test** — ถ้า fee/slippage/funding แพงขึ้น 2–3 เท่า ระบบยังรอดไหม")
        cs = S.cost_stress(bars, P, capital=initial_cash)
        st.dataframe(cs[["Cost ×", "Return %", "Max DD %", "Profit Factor", "Avg R", "Trades"]], use_container_width=True, hide_index=True)

        c1, c2 = st.columns(2)
        run_scan = c1.button("สแกนความทนทานของพารามิเตอร์ (plateau)")
        run_wf = c2.button("Walk-forward (out-of-sample จริง)", type="primary")
        if run_scan:
            with st.spinner("กำลังสแกน..."):
                scan = S.param_scan(bars, P, {"entry_n": [20, 30, 55], "atr_mult": [2.5, 3.0, 4.0]}, initial_cash, bt_coin)
            st.dataframe(scan[["entry_n", "atr_mult", "Return %", "Max DD %", "Profit Factor", "Avg R", "SQN", "Trades"]], use_container_width=True, hide_index=True)
            st.caption("ดูว่ากำไรกระจายเป็นบริเวณกว้าง ไม่ใช่จุดเดียวโดดเด่น ถ้ามีจุดเดียวที่ดี แปลว่า overfit")
        if run_wf:
            tb, teb = int(365 * BARS_PER_DAY), int(90 * BARS_PER_DAY)
            if len(bars) < tb + teb:
                st.error("ข้อมูลไม่พอสำหรับ walk-forward (ต้อง ≥ 455 วัน)")
            else:
                with st.spinner("กำลังทำ walk-forward..."):
                    folds, wtr, weq = S.walk_forward(bars, P, {"entry_n": [20, 30, 55], "atr_mult": [2.5, 3.0, 4.0]}, tb, teb, initial_cash, coin=bt_coin)
                st.markdown("**Walk-forward: train 365 วัน → test 90 วัน เลื่อนทีละ 90 วัน (เงินทุนต่อเนื่อง)**")
                if not weq.empty:
                    show_metrics(S.calc_metrics(wtr, weq, initial_cash))
                    fig = go.Figure(go.Scatter(x=weq.timestamp, y=weq.equity, name="OOS equity"))
                    fig.update_layout(height=340, title="Out-of-sample equity (stitched)")
                    st.plotly_chart(fig, use_container_width=True)
                st.dataframe(folds, use_container_width=True, hide_index=True)
        if not tr.empty:
            st.markdown("**รายการจำลองทั้งหมด**")
            st.dataframe(tr, use_container_width=True, hide_index=True)
            st.download_button("ดาวน์โหลด Backtest CSV", tr.to_csv(index=False).encode("utf-8-sig"),
                               file_name=f"{bt_coin.lower()}_v7_backtest.csv", mime="text/csv")
        st.warning("ไม่ได้จำลอง matching engine/liquidation tier ของ OKX; ระบบกันไม่ให้เปิดไม้ที่ stop อยู่ใกล้ liquidation แทน | Funding เป็นค่าสมมติ")

# --------------------------------------------------------------------------- tab 3: paper
with tabs[2]:
    st.subheader("Paper Trading — จำลองเท่านั้น")
    if "v7_cash" not in st.session_state:
        st.session_state.v7_cash = float(initial_cash)
        st.session_state.v7_positions = []
        st.session_state.v7_log = []
    p1, p2, p3 = st.columns(3)
    p1.metric("Cash", f"{st.session_state.v7_cash:,.2f} USDT")
    p2.metric("Open", len(st.session_state.v7_positions))
    p3.metric("Closed", len(st.session_state.v7_log))
    bars = get_bars(coin)
    live = S.add_signals(bars, P) if bars is not None and len(bars) > P.ema_slow + 50 else None
    if live is not None:
        last = live.iloc[-1]
        st.write(f"{coin}: **{last.signal_label}** | Close {last.close:,.4f} | ATR {last.atr / last.close * 100:.2f}% | Regime {last.regime}")
        if st.button("เปิดสถานะจำลองตามสัญญาณ", type="primary"):
            side = int(last.signal)
            if side == 0:
                st.warning("ไม่มีสัญญาณ breakout ที่ผ่านเกณฑ์ในแท่งล่าสุด")
            elif any(x["coin"] == coin for x in st.session_state.v7_positions):
                st.warning("มีสถานะของเหรียญนี้อยู่แล้ว")
            else:
                entry = float(last.close) * (1 + P.slip_pct / 100 if side == 1 else 1 - P.slip_pct / 100)
                dist = float(last.atr) * P.atr_mult
                cash = st.session_state.v7_cash
                if not S.entry_allowed(entry, dist, P):
                    st.error("ไม้นี้ไม่ผ่านตัวกรองต้นทุน/ความเสี่ยง liquidation")
                else:
                    qty, _ = S.position_size(cash, entry, dist, P)
                    notional = qty * entry
                    if qty <= 0 or notional / P.leverage + notional * P.fee_pct / 100 > cash:
                        st.error("วงเงิน margin ไม่เพียงพอ")
                    else:
                        fee = notional * P.fee_pct / 100
                        st.session_state.v7_cash -= fee
                        st.session_state.v7_positions.append({
                            "coin": coin, "side": "LONG" if side == 1 else "SHORT", "direction": side, "entry": entry,
                            "stop0": entry - side * dist, "qty": qty, "notional": notional, "entry_fee": fee,
                            "opened": datetime.now(timezone.utc).isoformat()})
                        st.success("เปิดสถานะจำลองแล้ว"); st.rerun()
    else:
        st.info("โหลดข้อมูลของเหรียญก่อน")
    for i, pos in enumerate(list(st.session_state.v7_positions)):
        cur_stop = pos["stop0"]
        if live is not None and pos["coin"] == coin:
            cur_stop = S.trail_stop_now(live, P, pos["direction"], pos["opened"], pos["entry"])
        st.write(f"{pos['coin']} {pos['side']} | Entry {pos['entry']:.4f} | Stop ปัจจุบัน (trailing) **{cur_stop:.4f}** | Qty {pos['qty']:.6f}")
        st.caption("ไม่มีเป้ากำไรตายตัว: ปิดเมื่อราคาแตะ stop (เฝ้าด้วยตนเอง ระบบไม่ได้ปิดให้อัตโนมัติ)")
        px = st.number_input(f"ราคาปิดจำลอง — {pos['coin']}", min_value=1e-8,
                             value=float(live.iloc[-1].close) if live is not None and pos["coin"] == coin else float(pos["entry"]),
                             format="%.6f", key=f"v7_px_{i}")
        if st.button(f"ปิดสถานะ {pos['coin']}", key=f"v7_close_{i}"):
            fill = px * (1 - P.slip_pct / 100 if pos["direction"] == 1 else 1 + P.slip_pct / 100)
            gross = (fill - pos["entry"]) * pos["qty"] * pos["direction"]
            exit_fee = fill * pos["qty"] * P.fee_pct / 100
            hrs = max(0, (datetime.now(timezone.utc) - datetime.fromisoformat(pos["opened"])).total_seconds() / 3600)
            fund = pos["notional"] * P.funding_8h_bps / 1e4 * int(hrs // 8) * pos["direction"]
            net = gross - pos["entry_fee"] - exit_fee - fund
            st.session_state.v7_cash += gross - exit_fee - fund
            st.session_state.v7_log.append({**pos, "exit": float(fill), "pnl_gross": gross, "exit_fee": exit_fee,
                                            "funding_cost": fund, "pnl_net": net, "closed": datetime.now(timezone.utc).isoformat()})
            st.session_state.v7_positions.pop(i)
            st.success(f"ปิดสถานะจำลอง | Net PnL {net:,.4f} USDT"); st.rerun()
    if st.session_state.v7_log:
        logdf = pd.DataFrame(st.session_state.v7_log)
        st.dataframe(logdf, use_container_width=True, hide_index=True)
        st.download_button("ดาวน์โหลด Paper CSV", logdf.to_csv(index=False).encode("utf-8-sig"), file_name="v7_paper_trading.csv", mime="text/csv")
    if st.button("รีเซ็ตบัญชีจำลอง"):
        st.session_state.v7_cash = float(initial_cash); st.session_state.v7_positions = []; st.session_state.v7_log = []; st.rerun()

# --------------------------------------------------------------------------- tab 4: guide
with tabs[3]:
    st.subheader("คู่มือ V7")
    st.markdown("""
### ทำไมเปลี่ยนจาก V6
- V6 เทรดบน 15m ด้วย stop 1.5 ATR ของ 15m (แคบมาก) ต้นทุนไป-กลับ 0.16% จึงกินสัดส่วนใหญ่ของความเสี่ยงต่อไม้ และ win rate ต่ำกว่าจุดคุ้มทุนของ R/R 2 ตั้งแต่ก่อนหักต้นทุน
- V7 ใช้ 4H/1D, breakout ตามแนวโน้ม, ไม่มี TP ตายตัว, trailing stop ปล่อยกำไรวิ่ง ต้นทุนต่อไม้เหลือเศษส่วนเล็กของความเสี่ยง

### กติกา
- **Regime:** Long เมื่อ EMA เร็ว > EMA ช้า และราคา > EMA ช้า | Short เมื่อกลับกัน (ปิด Short ได้)
- **Entry:** ราคาปิดทะลุ high สูงสุด N แท่งก่อนหน้า (Long) หรือ low ต่ำสุด (Short) → เข้าที่ราคาเปิดแท่งถัดไป
- **Stop:** เริ่มที่ 3 ATR แล้วเลื่อนตามด้วย chandelier (จุดสูงสุด − 3 ATR) และ Donchian exit ไม่ถอยหลัง
- **Size:** เสี่ยงคงที่ % ของ equity ต่อไม้ คำนวณรวม fee/slippage; กันไม้ที่ stop ใกล้ liquidation หรือแคบจนต้นทุนกินเกิน 1/8 ของระยะ stop
- **Validation:** cost stress, plateau ของพารามิเตอร์, walk-forward แบบเลื่อนช่วง (เลือกพารามิเตอร์จากอดีตแล้วเทรดช่วงถัดไปเท่านั้น)

### ข้อจำกัด
- Trend following ชนะน้อยครั้ง (win rate 30–45% เป็นเรื่องปกติ) กำไรมาจากไม้ใหญ่ ต้องทนช่วง drawdown และตลาดแกว่งไซด์เวย์
- ผลในอดีตไม่รับประกันอนาคต; ควรทดสอบ ≥ 2–3 ปี และหลายเหรียญ
- Liquidation/Funding เป็นแบบจำลองอย่างง่าย; ไม่มี API key และไม่มีการส่งคำสั่งจริง
""")

st.divider()
st.caption(f"AI Crypto Quant Analyst {APP_VERSION} | Educational Futures Simulation | OKX public data")
