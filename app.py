import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import ccxt
from datetime import datetime, timezone

st.set_page_config(page_title="AI Crypto Quant Analyst V2", page_icon="📈", layout="wide")

COINS = {
    "BTC": "BTC/USDT",
    "ETH": "ETH/USDT",
    "PI": "PI/USDT",
    "HYPE": "HYPE/USDT",
}

st.title("AI Crypto Quant Analyst V2")
st.caption("กลยุทธ์ B: สมดุลระหว่างคุณภาพสัญญาณ, Risk/Reward และการควบคุมความเสี่ยง | วิเคราะห์และจำลองเท่านั้น")

st.info(
    "เวอร์ชันนี้ใช้ข้อมูลตลาดสาธารณะจาก OKX ผ่าน CCXT เมื่อเลือกดึงข้อมูลสด "
    "สัญญาณเป็นระบบให้คะแนนเชิงกฎ (AI-style scoring) ไม่ใช่โมเดล Machine Learning "
    "และไม่มีการส่งคำสั่งซื้อขายเงินจริง"
)

with st.sidebar:
    st.header("ตั้งค่าระบบ")
    coin = st.selectbox("เหรียญ", list(COINS.keys()), index=0)
    exchange_id = st.selectbox("ตลาดข้อมูล", ["OKX"], index=0)
    limit = st.slider("จำนวนแท่ง 15m", min_value=300, max_value=3000, value=1000, step=100)
    fee_pct = st.number_input("ค่าธรรมเนียมต่อข้าง (%)", min_value=0.0, max_value=1.0, value=0.10, step=0.01)
    slippage_pct = st.number_input("Slippage ต่อข้าง (%)", min_value=0.0, max_value=1.0, value=0.05, step=0.01)
    initial_cash = st.number_input("เงินทุนจำลอง (USDT)", min_value=100.0, value=10000.0, step=500.0)
    risk_pct = st.slider("ความเสี่ยงต่อรายการ (%)", min_value=0.25, max_value=2.0, value=1.0, step=0.25)
    rr = st.slider("Risk / Reward เป้าหมาย", min_value=1.0, max_value=4.0, value=2.0, step=0.25)
    st.caption("ค่าเริ่มต้นเป็นตัวอย่าง ปรับได้ก่อนทดสอบ")

@st.cache_data(ttl=300, show_spinner=False)
def fetch_market(symbol, timeframe, limit):
    ex = ccxt.okx({"enableRateLimit": True, "timeout": 20000})
    ex.load_markets()
    if symbol not in ex.markets:
        raise ValueError(f"ไม่พบคู่ {symbol} บน OKX ในขณะนี้")
    rows = ex.fetch_ohlcv(symbol, timeframe=timeframe, limit=limit)
    if not rows:
        raise ValueError("ตลาดไม่ส่งข้อมูล OHLCV กลับมา")
    df = pd.DataFrame(rows, columns=["timestamp", "open", "high", "low", "close", "volume"])
    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
    return df.drop_duplicates("timestamp").sort_values("timestamp").reset_index(drop=True)

def indicators(df):
    d = df.copy()
    for n in (20, 50, 200):
        d[f"ema{n}"] = d["close"].ewm(span=n, adjust=False).mean()
    delta = d["close"].diff()
    gain = delta.clip(lower=0).ewm(alpha=1/14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1/14, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    d["rsi"] = 100 - 100 / (1 + rs)
    ema12 = d["close"].ewm(span=12, adjust=False).mean()
    ema26 = d["close"].ewm(span=26, adjust=False).mean()
    d["macd"] = ema12 - ema26
    d["macd_signal"] = d["macd"].ewm(span=9, adjust=False).mean()
    tr = pd.concat([
        d["high"] - d["low"],
        (d["high"] - d["close"].shift()).abs(),
        (d["low"] - d["close"].shift()).abs()
    ], axis=1).max(axis=1)
    d["atr"] = tr.ewm(alpha=1/14, adjust=False).mean()
    d["vol_sma20"] = d["volume"].rolling(20).mean()
    return d

def make_signals(df15, df1h):
    a = indicators(df15)
    h = indicators(df1h)[["timestamp", "close", "ema50", "ema200"]].rename(
        columns={"close":"h_close", "ema50":"h_ema50", "ema200":"h_ema200"}
    )
    # Shift 1H timestamps forward so a 15m row can only use a completed 1H candle.
    h["timestamp"] = h["timestamp"] + pd.Timedelta(hours=1)
    # Use only the last fully available 1H candle at or before each 15m candle.
    a = pd.merge_asof(a.sort_values("timestamp"), h.sort_values("timestamp"),
                      on="timestamp", direction="backward")
    a["trend_up"] = a["h_ema50"] > a["h_ema200"]
    a["trend_down"] = a["h_ema50"] < a["h_ema200"]
    a["vol_ok"] = a["volume"] > a["vol_sma20"]
    a["long_score"] = (
        a["trend_up"].astype(int)
        + (a["close"] > a["ema20"]).astype(int)
        + ((a["rsi"] >= 50) & (a["rsi"] <= 68)).astype(int)
        + (a["macd"] > a["macd_signal"]).astype(int)
        + a["vol_ok"].astype(int)
    )
    a["short_score"] = (
        a["trend_down"].astype(int)
        + (a["close"] < a["ema20"]).astype(int)
        + ((a["rsi"] >= 32) & (a["rsi"] <= 50)).astype(int)
        + (a["macd"] < a["macd_signal"]).astype(int)
        + a["vol_ok"].astype(int)
    )
    # Require 4/5 checks and an aligned 1H trend. Signals execute at next candle open.
    a["signal"] = np.where((a["long_score"] >= 4) & a["trend_up"], 1,
                    np.where((a["short_score"] >= 4) & a["trend_down"], -1, 0))
    return a

def run_backtest(d, cash, fee, slip, risk_pct, rr):
    cash_now = float(cash)
    equity = []
    trades = []
    pos = None
    fee_rate = fee / 100
    slip_rate = slip / 100
    for i in range(1, len(d)):
        row = d.iloc[i]
        prev = d.iloc[i-1]
        ts = row["timestamp"]
        if pos is not None:
            exit_price, reason = None, None
            if pos["side"] == 1:
                if row["low"] <= pos["stop"]:
                    exit_price, reason = pos["stop"], "Stop Loss"
                elif row["high"] >= pos["target"]:
                    exit_price, reason = pos["target"], "Take Profit"
            else:
                if row["high"] >= pos["stop"]:
                    exit_price, reason = pos["stop"], "Stop Loss"
                elif row["low"] <= pos["target"]:
                    exit_price, reason = pos["target"], "Take Profit"
            if exit_price is not None:
                exit_fill = exit_price * (1 - slip_rate if pos["side"] == 1 else 1 + slip_rate)
                gross = (exit_fill - pos["entry"]) * pos["qty"] * pos["side"]
                exit_fee = abs(exit_fill * pos["qty"]) * fee_rate
                pnl = gross - exit_fee
                cash_now += pnl
                trades.append({
                    "Entry Time": pos["time"], "Exit Time": ts,
                    "Side": "LONG" if pos["side"] == 1 else "SHORT",
                    "Entry": pos["entry"], "Exit": exit_fill,
                    "Qty": pos["qty"], "PnL": pnl, "Return %": pnl / max(pos["risk_cash"], 1e-9) * 100,
                    "Reason": reason
                })
                pos = None
        if pos is None and int(prev["signal"]) != 0 and np.isfinite(row["open"]) and np.isfinite(prev["atr"]) and prev["atr"] > 0:
            side = int(prev["signal"])
            raw_entry = float(row["open"])
            entry = raw_entry * (1 + slip_rate if side == 1 else 1 - slip_rate)
            stop_dist = float(prev["atr"]) * 1.5
            risk_cash = max(cash_now, 0) * risk_pct / 100
            qty = risk_cash / stop_dist if stop_dist > 0 else 0
            if qty > 0:
                stop = entry - side * stop_dist
                target = entry + side * stop_dist * rr
                entry_fee = abs(entry * qty) * fee_rate
                cash_now -= entry_fee
                pos = {"side": side, "entry": entry, "stop": stop, "target": target,
                       "qty": qty, "time": ts, "risk_cash": risk_cash}
        mark = cash_now
        if pos is not None:
            mark += (float(row["close"]) - pos["entry"]) * pos["qty"] * pos["side"]
        equity.append({"timestamp": ts, "equity": mark})
    if pos is not None:
        last = d.iloc[-1]
        px = float(last["close"]) * (1 - slip_rate if pos["side"] == 1 else 1 + slip_rate)
        pnl = (px - pos["entry"]) * pos["qty"] * pos["side"] - abs(px * pos["qty"]) * fee_rate
        cash_now += pnl
        trades.append({"Entry Time":pos["time"],"Exit Time":last["timestamp"],
                       "Side":"LONG" if pos["side"]==1 else "SHORT","Entry":pos["entry"],
                       "Exit":px,"Qty":pos["qty"],"PnL":pnl,"Return %":pnl/max(pos["risk_cash"],1e-9)*100,
                       "Reason":"End of data"})
    tdf = pd.DataFrame(trades)
    eq = pd.DataFrame(equity)
    if not eq.empty:
        eq["peak"] = eq["equity"].cummax()
        eq["drawdown_pct"] = (eq["equity"] / eq["peak"] - 1) * 100
    return tdf, eq, cash_now

def metrics(trades, equity, initial):
    if trades.empty:
        return {"Return %": (equity["equity"].iloc[-1]/initial-1)*100 if not equity.empty else 0,
                "Win Rate %": 0, "Profit Factor": 0, "Max DD %": float(equity["drawdown_pct"].min()) if not equity.empty else 0,
                "Trades": 0, "Expectancy": 0}
    wins = trades.loc[trades.PnL > 0, "PnL"]
    losses = trades.loc[trades.PnL < 0, "PnL"]
    pf = wins.sum() / abs(losses.sum()) if losses.sum() < 0 else float("inf") if wins.sum() > 0 else 0
    final = equity["equity"].iloc[-1] if not equity.empty else initial + trades.PnL.sum()
    return {"Return %": (final/initial-1)*100, "Win Rate %": (trades.PnL.gt(0).mean()*100),
            "Profit Factor": pf, "Max DD %": float(equity["drawdown_pct"].min()) if not equity.empty else 0,
            "Trades": len(trades), "Expectancy": trades.PnL.mean()}

tab1, tab2, tab3 = st.tabs(["ตลาดและสัญญาณ", "Backtest", "Paper Trading"])

with tab1:
    st.subheader(f"ข้อมูลตลาด: {coin}")
    c1, c2 = st.columns([1, 3])
    with c1:
        load = st.button("ดึงข้อมูลตลาดจาก OKX", type="primary", use_container_width=True)
    if load:
        try:
            with st.spinner("กำลังดึงข้อมูล 15m และ 1H จาก OKX..."):
                sym = COINS[coin]
                d15 = fetch_market(sym, "15m", limit)
                d1h = fetch_market(sym, "1h", min(1000, max(250, limit//4)))
                st.session_state["market15"] = d15
                st.session_state["market1h"] = d1h
                st.session_state["active_coin"] = coin
                st.success(f"โหลดข้อมูล {coin} สำเร็จ: 15m {len(d15)} แท่ง / 1H {len(d1h)} แท่ง")
        except Exception as e:
            st.error(f"ดึงข้อมูลไม่สำเร็จ: {e}")
            st.caption("ตรวจสอบว่าเหรียญมีคู่ USDT บน OKX หรือไม่ หรือใช้ CSV ในส่วน Backtest")
    if "market15" in st.session_state and st.session_state.get("active_coin") == coin:
        sig = make_signals(st.session_state["market15"], st.session_state["market1h"])
        last = sig.iloc[-1]
        side = "BUY / LONG" if last.signal == 1 else "SELL / SHORT" if last.signal == -1 else "WAIT"
        score = int(max(last.long_score, last.short_score))
        col1, col2, col3 = st.columns(3)
        col1.metric("สัญญาณล่าสุด", side)
        col2.metric("Signal score", f"{score}/5")
        col3.metric("RSI 15m", f"{last.rsi:.1f}" if pd.notna(last.rsi) else "N/A")
        st.caption(f"เวลาข้อมูลล่าสุด: {last.timestamp} | เหรียญ: {coin}")
        fig = go.Figure()
        fig.add_trace(go.Candlestick(x=sig.timestamp, open=sig.open, high=sig.high, low=sig.low, close=sig.close, name="15m"))
        fig.add_trace(go.Scatter(x=sig.timestamp, y=sig.ema20, name="EMA 20"))
        fig.add_trace(go.Scatter(x=sig.timestamp, y=sig.ema50, name="EMA 50"))
        fig.update_layout(height=520, xaxis_rangeslider_visible=False)
        st.plotly_chart(fig, use_container_width=True)
        st.dataframe(sig[["timestamp","close","ema20","ema50","rsi","macd","long_score","short_score","signal"]].tail(20), use_container_width=True)
    else:
        st.warning("กดปุ่มดึงข้อมูลตลาดเพื่อเริ่มวิเคราะห์ หรือใช้ CSV ในแท็บ Backtest")

with tab2:
    st.subheader("Backtest กลยุทธ์ B")
    st.write("กฎหลัก: แนวโน้ม 1H ด้วย EMA50/200 + คะแนน 15m จาก EMA20, RSI, MACD และ Volume; เข้าแท่งถัดไป; Stop = 1.5 ATR; Target ตาม Risk/Reward")
    uploaded = st.file_uploader("อัปโหลด CSV OHLCV (timestamp, open, high, low, close, volume)", type=["csv"], key="bt_csv")
    source = None
    if uploaded is not None:
        try:
            source = pd.read_csv(uploaded)
            source["timestamp"] = pd.to_datetime(source["timestamp"], utc=True)
        except Exception as e:
            st.error(f"อ่าน CSV ไม่ได้: {e}")
    elif "market15" in st.session_state:
        source = st.session_state["market15"].copy()
    if source is not None:
        if not set(["timestamp","open","high","low","close","volume"]).issubset(source.columns):
            st.error("CSV ต้องมีคอลัมน์ timestamp, open, high, low, close, volume")
        else:
            source = source.sort_values("timestamp").drop_duplicates("timestamp")
            # derive 1h bars from 15m CSV for a self-contained reproducible backtest
            h = source.set_index("timestamp").resample("1h").agg(
                {"open":"first","high":"max","low":"min","close":"last","volume":"sum"}).dropna().reset_index()
            sig = make_signals(source, h)
            trades, eq, final_cash = run_backtest(sig, initial_cash, fee_pct, slippage_pct, risk_pct, rr)
            m = metrics(trades, eq, initial_cash)
            cols = st.columns(6)
            for c, (k,v) in zip(cols, m.items()):
                c.metric(k, f"{v:.2f}" if isinstance(v,(int,float,np.floating)) else str(v))
            if not eq.empty:
                fig = go.Figure()
                fig.add_trace(go.Scatter(x=eq.timestamp, y=eq.equity, name="Equity"))
                fig.update_layout(height=350, title="Equity Curve")
                st.plotly_chart(fig, use_container_width=True)
            st.write("รายการจำลอง")
            st.dataframe(trades, use_container_width=True)
            st.download_button("ดาวน์โหลดรายการ Backtest CSV", trades.to_csv(index=False).encode("utf-8-sig"),
                               file_name=f"{coin.lower()}_backtest_trades.csv", mime="text/csv")
            st.caption("ผลลัพธ์เป็นการจำลองตามสมมติฐาน ไม่รับประกันผลในอนาคต และควรทดสอบ out-of-sample เพิ่มเติม")
    else:
        st.info("อัปโหลด CSV หรือดึงข้อมูลตลาดจากแท็บตลาดและสัญญาณก่อน")

with tab3:
    st.subheader("Paper Trading — จำลองเท่านั้น")
    st.caption("ไม่มีการเชื่อมต่อ private API และไม่มีคำสั่งซื้อขายเงินจริง สถานะจะอยู่ใน session ของแอปนี้")
    if "paper_cash" not in st.session_state:
        st.session_state["paper_cash"] = float(initial_cash)
        st.session_state["paper_positions"] = []
        st.session_state["paper_log"] = []
    p1, p2 = st.columns(2)
    p1.metric("เงินสดจำลอง", f"{st.session_state['paper_cash']:,.2f} USDT")
    p2.metric("สถานะเปิด", str(len(st.session_state["paper_positions"])))
    with st.form("paper_order"):
        side = st.selectbox("ทิศทาง", ["LONG", "SHORT"])
        entry = st.number_input("ราคาเข้า (USDT)", min_value=0.000001, value=100.0, format="%.6f")
        stop = st.number_input("Stop Loss", min_value=0.000001, value=98.5, format="%.6f")
        target = st.number_input("Take Profit", min_value=0.000001, value=103.0, format="%.6f")
        qty = st.number_input("ขนาด (เหรียญ)", min_value=0.000001, value=0.01, format="%.6f")
        submitted = st.form_submit_button("เปิดสถานะจำลอง")
        if submitted:
            valid = (side=="LONG" and stop < entry < target) or (side=="SHORT" and target < entry < stop)
            if not valid:
                st.error("ตรวจสอบลำดับราคา Entry / Stop / Target")
            else:
                st.session_state["paper_positions"].append({
                    "coin":coin,"side":side,"entry":entry,"stop":stop,"target":target,"qty":qty,
                    "opened":datetime.now(timezone.utc).isoformat()
                })
                st.success("สร้างสถานะจำลองแล้ว")
    if st.session_state["paper_positions"]:
        st.write("สถานะเปิด")
        st.dataframe(pd.DataFrame(st.session_state["paper_positions"]), use_container_width=True)
        idx = st.selectbox("เลือกสถานะเพื่อปิด", list(range(len(st.session_state["paper_positions"]))))
        exit_px = st.number_input("ราคาปิดจำลอง", min_value=0.000001, value=100.0, format="%.6f")
        if st.button("ปิดสถานะจำลอง"):
            p = st.session_state["paper_positions"].pop(idx)
            direction = 1 if p["side"]=="LONG" else -1
            pnl = (exit_px-p["entry"])*p["qty"]*direction
            fees = (p["entry"]+exit_px)*p["qty"]*fee_pct/100
            net = pnl-fees
            st.session_state["paper_cash"] += net
            st.session_state["paper_log"].append({**p,"exit":exit_px,"pnl_net":net,
                                                   "closed":datetime.now(timezone.utc).isoformat()})
            st.success(f"ปิดสถานะจำลองแล้ว | PnL สุทธิ {net:,.4f} USDT")
    if st.session_state["paper_log"]:
        st.write("ประวัติ Paper Trading")
        logdf = pd.DataFrame(st.session_state["paper_log"])
        st.dataframe(logdf, use_container_width=True)
        st.download_button("ดาวน์โหลดประวัติ Paper Trading", logdf.to_csv(index=False).encode("utf-8-sig"),
                           file_name="paper_trading_log.csv", mime="text/csv")
    if st.button("รีเซ็ต Paper Trading"):
        st.session_state["paper_cash"] = float(initial_cash)
        st.session_state["paper_positions"] = []
        st.session_state["paper_log"] = []
        st.rerun()

st.divider()
st.caption("คำเตือน: เครื่องมือนี้มีไว้เพื่อการศึกษาและจำลองเท่านั้น ไม่ใช่คำแนะนำการลงทุน ไม่รับประกัน Win Rate หรือกำไร")
