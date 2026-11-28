import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go

st.set_page_config(page_title="AI Crypto Quant Analyst", layout="wide")
st.title("AI Crypto Quant Analyst")
st.caption("เครื่องมือศึกษา Technical Analysis และจำลองกลยุทธ์ Day Trading เท่านั้น — ไม่มีการส่งคำสั่งซื้อขายเงินจริง")

st.info(
    "ต้นแบบนี้ใช้กฎเชิงเทคนิคที่อธิบายได้ ไม่ใช่โมเดล AI ที่ผ่านการฝึก และไม่รับประกันผลตอบแทน "
    "ผลลัพธ์ขึ้นกับคุณภาพข้อมูลและสมมติฐานในการจำลอง"
)

with st.sidebar:
    st.header("ตั้งค่าการจำลอง")
    fee_pct = st.number_input("ค่าธรรมเนียมต่อครั้ง (%)", min_value=0.0, max_value=2.0, value=0.10, step=0.01)
    slippage_pct = st.number_input("Slippage ต่อครั้ง (%)", min_value=0.0, max_value=2.0, value=0.05, step=0.01)
    initial_cash = st.number_input("เงินเริ่มต้นจำลอง", min_value=100.0, value=10000.0, step=500.0)
    annualization = st.number_input("จำนวนแท่งต่อปี (15m ประมาณ 35,040)", min_value=100, max_value=100000, value=35040, step=100)

uploaded = st.file_uploader("อัปโหลดไฟล์ CSV ข้อมูลแท่งเทียน 15 นาที (OHLCV)", type=["csv"])
st.markdown("คอลัมน์ที่ต้องมี: `timestamp, open, high, low, close, volume` — timestamp ต้องเรียงตามเวลา")

def load_data(file):
    df = pd.read_csv(file)
    df.columns = [c.strip().lower() for c in df.columns]
    required = ["timestamp", "open", "high", "low", "close", "volume"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError("ไม่พบคอลัมน์: " + ", ".join(missing))
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce", utc=True)
    for c in required[1:]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=required).sort_values("timestamp").drop_duplicates("timestamp")
    df = df.set_index("timestamp")
    if len(df) < 300:
        raise ValueError("ข้อมูลน้อยเกินไป ควรมีอย่างน้อย 300 แท่ง")
    return df

def rsi(series, period=14):
    delta = series.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1/period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1/period, min_periods=period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))

def add_indicators(df):
    x = df.copy()
    x["ema20"] = x.close.ewm(span=20, adjust=False).mean()
    x["ema50"] = x.close.ewm(span=50, adjust=False).mean()
    x["ema200"] = x.close.ewm(span=200, adjust=False).mean()
    x["rsi14"] = rsi(x.close, 14)
    fast = x.close.ewm(span=12, adjust=False).mean()
    slow = x.close.ewm(span=26, adjust=False).mean()
    x["macd"] = fast - slow
    x["macd_signal"] = x.macd.ewm(span=9, adjust=False).mean()
    prev_close = x.close.shift(1)
    tr = pd.concat([
        x.high - x.low,
        (x.high - prev_close).abs(),
        (x.low - prev_close).abs()
    ], axis=1).max(axis=1)
    x["atr14"] = tr.ewm(alpha=1/14, min_periods=14, adjust=False).mean()
    x["volume_sma20"] = x.volume.rolling(20).mean()

    # สร้างแท่ง 1H และเลื่อน 1 ชั่วโมง เพื่อใช้เฉพาะข้อมูลชั่วโมงที่ปิดแล้ว
    hourly = x[["open", "high", "low", "close", "volume"]].resample("1h").agg({
        "open": "first", "high": "max", "low": "min",
        "close": "last", "volume": "sum"
    }).dropna()
    hourly["h_ema50"] = hourly.close.ewm(span=50, adjust=False).mean()
    hourly["h_ema200"] = hourly.close.ewm(span=200, adjust=False).mean()
    hourly["h_trend"] = (hourly.h_ema50 > hourly.h_ema200).astype(int)
    # ใช้ค่าของแท่ง 1H ก่อนหน้าเท่านั้น ลด look-ahead bias
    x["h_trend"] = hourly.h_trend.shift(1).reindex(x.index, method="ffill")
    return x

def run_backtest(x, fee, slip, cash):
    z = x.copy()
    # Long/flat educational baseline; signal ใช้ข้อมูลแท่งที่ปิดแล้ว
    z["signal"] = (
        (z.h_trend == 1) &
        (z.close > z.ema20) &
        (z.rsi14 > 50) &
        (z.macd > z.macd_signal) &
        (z.volume > z.volume_sma20)
    ).astype(int)
    # เข้าถือสถานะในแท่งถัดไป ไม่ใช้ราคาปิดแท่งที่สร้างสัญญาณ
    z["position"] = z.signal.shift(1).fillna(0)
    z["asset_return"] = z.close.pct_change().fillna(0)
    z["turnover"] = z.position.diff().abs().fillna(z.position.abs())
    cost = (fee + slip) / 100.0
    z["strategy_return"] = z.position * z.asset_return - z.turnover * cost
    z["equity"] = cash * (1 + z.strategy_return).cumprod()
    z["buy_hold"] = cash * (1 + z.asset_return).cumprod()
    z["drawdown"] = z.equity / z.equity.cummax() - 1
    return z

if uploaded is None:
    st.markdown("### วิธีเริ่มต้น")
    st.write("ส่งออกข้อมูลแท่งเทียน 15m จากแหล่งข้อมูลที่คุณใช้เป็น CSV แล้วอัปโหลดที่นี่ ระบบจะคำนวณตัวชี้วัดและจำลองกลยุทธ์ให้")
    st.write("ไฟล์ตัวอย่างและคู่มืออยู่ในชุดดาวน์โหลด")
    st.stop()

try:
    raw = load_data(uploaded)
    data = add_indicators(raw)
    result = run_backtest(data, fee_pct, slippage_pct, initial_cash)
except Exception as e:
    st.error(f"อ่านหรือประมวลผลข้อมูลไม่สำเร็จ: {e}")
    st.stop()

valid = result.dropna(subset=["rsi14", "atr14", "h_trend"]).copy()
if len(valid) < 30:
    st.error("ข้อมูลที่ใช้คำนวณได้ยังไม่เพียงพอ ลองใช้ข้อมูลย้อนหลังที่ยาวขึ้น")
    st.stop()

rets = valid.strategy_return
equity = valid.equity
total_return = equity.iloc[-1] / initial_cash - 1
peak = equity.cummax()
max_dd = (equity / peak - 1).min()
trade_changes = valid.position.diff().fillna(valid.position).abs()
entries = int(((valid.position == 1) & (valid.position.shift(1).fillna(0) == 0)).sum())
# นับรอบที่ปิดแล้วจากการเปลี่ยน 1 -> 0
closed = int(((valid.position == 0) & (valid.position.shift(1).fillna(0) == 1)).sum())
bar_wins = int((rets[valid.position == 1] > 0).sum())
bar_losses = int((rets[valid.position == 1] < 0).sum())
profit_factor = (
    rets[rets > 0].sum() / abs(rets[rets < 0].sum())
    if (rets < 0).any() else np.nan
)
avg_bar = rets.mean()
vol = rets.std()
sharpe = (avg_bar / vol * np.sqrt(annualization)) if vol and not np.isnan(vol) else np.nan

c1, c2, c3, c4 = st.columns(4)
c1.metric("ผลตอบแทนจำลอง", f"{total_return*100:.2f}%")
c2.metric("Maximum Drawdown", f"{max_dd*100:.2f}%")
c3.metric("Profit Factor", "N/A" if pd.isna(profit_factor) else f"{profit_factor:.2f}")
c4.metric("รอบที่ปิดแล้ว", f"{closed}")

fig = go.Figure()
fig.add_trace(go.Scatter(x=result.index, y=result.close, name="Close", line=dict(width=1)))
fig.add_trace(go.Scatter(x=result.index, y=result.ema20, name="EMA 20", line=dict(width=1)))
fig.add_trace(go.Scatter(x=result.index, y=result.ema50, name="EMA 50", line=dict(width=1)))
fig.update_layout(title="ราคาและ EMA", xaxis_title="เวลา", yaxis_title="ราคา", height=420)
st.plotly_chart(fig, use_container_width=True)

eq = go.Figure()
eq.add_trace(go.Scatter(x=result.index, y=result.equity, name="Strategy", line=dict(width=2)))
eq.add_trace(go.Scatter(x=result.index, y=result.buy_hold, name="Buy & Hold benchmark", line=dict(width=1)))
eq.update_layout(title="Equity Curve (จำลอง)", xaxis_title="เวลา", yaxis_title="มูลค่าพอร์ตจำลอง", height=360)
st.plotly_chart(eq, use_container_width=True)

d1, d2, d3 = st.columns(3)
d1.metric("จำนวนจุดที่ถือสถานะ", f"{int((valid.position == 1).sum())} แท่ง")
d2.metric("Sharpe Ratio โดยประมาณ", "N/A" if pd.isna(sharpe) else f"{sharpe:.2f}")
d3.metric("ค่าเฉลี่ยผลตอบแทนต่อแท่ง", f"{avg_bar*100:.4f}%")

st.subheader("สถานะล่าสุดเพื่อการศึกษา")
last = valid.iloc[-1]
status = "มีเงื่อนไขแนวโน้มขาขึ้นครบตามกฎ" if last.signal == 1 else "ยังไม่ครบเงื่อนไขตามกฎ"
st.write(f"**ผลการประเมิน:** {status}")
st.write(f"RSI(14): {last.rsi14:.2f} · MACD: {last.macd:.6g} · ATR(14): {last.atr14:.6g}")
st.caption("สถานะนี้เป็นผลจากกฎจำลอง ไม่ใช่คำแนะนำซื้อขายหรือสัญญาณให้ดำเนินการจริง")

st.subheader("ตารางข้อมูลล่าสุด")
st.dataframe(valid[["open","high","low","close","volume","ema20","ema50","ema200","rsi14","macd","macd_signal","atr14","h_trend","signal","equity"]].tail(100), use_container_width=True)

csv = result.reset_index().to_csv(index=False).encode("utf-8-sig")
st.download_button("ดาวน์โหลดผลการจำลอง CSV", csv, "backtest_results.csv", "text/csv")

with st.expander("ข้อจำกัดและวิธีอ่านผล"):
    st.markdown("""
    - กลยุทธ์ตัวอย่างเป็น **Long/Flat** ไม่ใช้ Leverage และไม่เปิด Short
    - Win rate ที่แสดงไม่ได้คำนวณจากแท่งกำไร/ขาดทุน เพราะการนับแท่งไม่เท่ากับการนับรอบเทรด จึงควรเพิ่ม trade ledger ก่อนใช้เปรียบเทียบกลยุทธ์อย่างจริงจัง
    - ต้องทดสอบหลายช่วงตลาดและทำ walk-forward / out-of-sample testing
    - ผลจำลองไม่รับประกันผลในอนาคต และอาจต่างจากตลาดจริงเพราะสภาพคล่อง ค่าธรรมเนียม และ slippage
    - ห้ามนำผลจากข้อมูลชุดเดียวที่ใช้ปรับกฎมาอ้างว่าเป็นผลทดสอบอิสระ
    """)
