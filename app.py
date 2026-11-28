import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import ccxt
from datetime import datetime, timezone

APP_VERSION = "V7.0"
COINS = {
    "BTC": ["BTC/USDT:USDT", "BTC/USDT"],
    "ETH": ["ETH/USDT:USDT", "ETH/USDT"],
    "PI": ["PI/USDT:USDT", "PI/USDT"],
    "HYPE": ["HYPE/USDT:USDT", "HYPE/USDT"],
}
REQUIRED = ["timestamp", "open", "high", "low", "close", "volume"]

st.set_page_config(page_title="AI Crypto Quant Analyst V7", page_icon="📊", layout="wide")
st.title("AI Crypto Quant Analyst V7 — Adaptive Balanced")
st.caption("Futures-style simulation only | OKX public OHLCV | 15m execution + confirmed 1H trend | Backtest & Paper Trading")
st.info("V7 เป็นเครื่องมือศึกษาและจำลองเท่านั้น ไม่มี API key ไม่มีการส่งคำสั่งซื้อขายจริง และไม่เชื่อมบัญชีซื้อขาย")

with st.sidebar:
    st.header("ตั้งค่าการจำลอง")
    coin = st.selectbox("เหรียญหลัก", list(COINS), index=0)
    history_days = st.selectbox("ข้อมูลย้อนหลัง", [30, 60, 90, 180], index=2, format_func=lambda x: f"{x} วัน")
    fee_pct = st.number_input("ค่าธรรมเนียมต่อข้าง (%)", 0.0, 1.0, 0.05, 0.01)
    slippage_pct = st.number_input("Slippage ต่อข้าง (%)", 0.0, 1.0, 0.03, 0.01)
    initial_cash = st.number_input("เงินทุนจำลอง (USDT)", 100.0, 1_000_000.0, 10000.0, 500.0)
    leverage = st.select_slider("Leverage จำลอง", options=[1.0, 1.5, 2.0, 3.0, 5.0], value=1.0)
    risk_pct = st.slider("ความเสี่ยงต่อรายการ (% Equity)", 0.25, 1.5, 0.50, 0.25)
    rr = st.slider("Risk / Reward", 1.25, 3.0, 2.0, 0.25)
    margin_cap_pct = st.slider("Initial margin cap (% Equity)", 10, 60, 35, 5)
    mmr_pct = st.number_input("Maintenance margin สมมติ (%)", 0.1, 5.0, 0.5, 0.1)
    funding_8h_bps = st.number_input("Funding rate สมมติ ต่อ 8 ชม. (bps; บวก = Long จ่าย)", -100.0, 100.0, 0.0, 0.5)
    st.caption("ค่าเริ่มต้นจำลอง 1x (ปรับได้), risk 0.5%, SL 1.5 ATR; คะแนนเข้าเปลี่ยนตาม volatility regime. Funding เป็นสมมติฐาน ไม่ใช่อัตราสดจาก OKX")

@st.cache_data(ttl=180, show_spinner=False)
def fetch_okx_history(coin_name, timeframe, days):
    ex = ccxt.okx({"enableRateLimit": True, "timeout": 30000})
    markets = ex.load_markets()
    symbol = next((s for s in COINS[coin_name] if s in markets and markets[s].get("active", True)), None)
    if symbol is None:
        raise ValueError(f"ไม่พบคู่ตลาดที่รองรับสำหรับ {coin_name} บน OKX")
    tf_ms = ex.parse_timeframe(timeframe) * 1000
    now_ms = ex.milliseconds()
    since = now_ms - int(days * 86400000)
    rows, seen = [], set()
    for _ in range(100):
        batch = ex.fetch_ohlcv(symbol, timeframe=timeframe, since=since, limit=300)
        if not batch:
            break
        rows.extend(r for r in batch if r[0] not in seen)
        seen.update(r[0] for r in batch)
        newest = max(r[0] for r in batch)
        nxt = newest + tf_ms
        if nxt <= since or nxt >= now_ms or len(batch) < 300:
            break
        since = nxt
    if not rows:
        raise ValueError(f"OKX ไม่ส่งข้อมูล {timeframe} สำหรับ {symbol}")
    d = pd.DataFrame(rows, columns=REQUIRED)
    d["timestamp"] = pd.to_datetime(d.timestamp, unit="ms", utc=True)
    for c in REQUIRED[1:]:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    d = d.dropna(subset=REQUIRED).drop_duplicates("timestamp").sort_values("timestamp")
    now = pd.Timestamp.now(tz="UTC")
    d = d[d.timestamp + pd.Timedelta(milliseconds=tf_ms) <= now].reset_index(drop=True)
    if len(d) < 250:
        raise ValueError(f"มีแท่งปิดสมบูรณ์เพียง {len(d)} แท่ง; ต้องมีอย่างน้อย 250")
    return d, symbol

def normalize_ohlcv(df):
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
    if len(d) < 250:
        raise ValueError(f"ข้อมูลมี {len(d)} แท่ง; ต้องมีอย่างน้อย 250 แท่ง 15m")
    return d

def indicators(df):
    d = df.copy().sort_values("timestamp").drop_duplicates("timestamp").reset_index(drop=True)
    for n in (20, 50, 200):
        d[f"ema{n}"] = d.close.ewm(span=n, adjust=False).mean()
    delta = d.close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1/14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1/14, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    d["rsi"] = (100 - 100/(1+rs)).fillna(50)
    e12, e26 = d.close.ewm(span=12, adjust=False).mean(), d.close.ewm(span=26, adjust=False).mean()
    d["macd"] = e12-e26
    d["macd_signal"] = d.macd.ewm(span=9, adjust=False).mean()
    prev = d.close.shift()
    tr = pd.concat([(d.high-d.low), (d.high-prev).abs(), (d.low-prev).abs()], axis=1).max(axis=1)
    d["atr"] = tr.ewm(alpha=1/14, adjust=False).mean()
    d["atr_pct"] = d.atr/d.close*100
    d["vol_sma20"] = d.volume.rolling(20).mean()
    up, down = d.high.diff(), -d.low.diff()
    plus_dm = pd.Series(np.where((up > down)&(up > 0), up, 0.0), index=d.index)
    minus_dm = pd.Series(np.where((down > up)&(down > 0), down, 0.0), index=d.index)
    atr_s = tr.ewm(alpha=1/14, adjust=False).mean().replace(0, np.nan)
    pdi = 100*plus_dm.ewm(alpha=1/14, adjust=False).mean()/atr_s
    mdi = 100*minus_dm.ewm(alpha=1/14, adjust=False).mean()/atr_s
    dx = 100*(pdi-mdi).abs()/(pdi+mdi).replace(0, np.nan)
    d["adx"] = dx.ewm(alpha=1/14, adjust=False).mean().fillna(0)
    d["ema50_slope"] = d.ema50.pct_change(5)*100
    return d

def make_hourly_from_15m(df):
    """Only accept hourly bars made from exactly four contiguous, aligned 15m candles."""
    d = df.copy().sort_values("timestamp").drop_duplicates("timestamp")
    if d.empty:
        return pd.DataFrame(columns=REQUIRED)
    idx = d.set_index("timestamp")
    hourly = idx.resample("1h", label="left", closed="left").agg(
        open=("open", "first"), high=("high", "max"), low=("low", "min"),
        close=("close", "last"), volume=("volume", "sum"), count=("close", "count"))
    hourly = hourly[(hourly["count"] == 4)].drop(columns="count").dropna().reset_index()
    # Reject misaligned source timestamps and ensure each constituent bar is exactly 15m apart.
    valid_hours = []
    for ts, grp in idx.groupby(pd.Grouper(freq="1h")):
        if len(grp) == 4 and (grp.index.minute % 15 == 0).all() and (grp.index[1:] - grp.index[:-1] == pd.Timedelta(minutes=15)).all():
            valid_hours.append(ts)
    hourly = hourly[hourly.timestamp.isin(valid_hours)].reset_index(drop=True)
    return hourly

def build_signals(df15, df1h):
    """Adaptive Balanced rules. All rolling volatility thresholds use prior bars only."""
    a = indicators(df15)
    h = indicators(df1h)[["timestamp", "close", "ema50", "ema200", "adx"]].rename(
        columns={"close":"h_close", "ema50":"h_ema50", "ema200":"h_ema200", "adx":"h_adx"})
    # A 1H candle is usable only after its close time.
    h["timestamp"] = h.timestamp + pd.Timedelta(hours=1)
    a = pd.merge_asof(a.sort_values("timestamp"), h.sort_values("timestamp"), on="timestamp", direction="backward")
    a["trend_up"] = (a.h_ema50 > a.h_ema200) & (a.h_close > a.h_ema200) & (a.h_adx >= 16)
    a["trend_down"] = (a.h_ema50 < a.h_ema200) & (a.h_close < a.h_ema200) & (a.h_adx >= 16)
    a["market_regime"] = np.select([a.trend_up, a.trend_down, a.adx < 16], ["UPTREND", "DOWNTREND", "RANGE"], default="MIXED")
    # Dynamic ATR% rank: compare current volatility with the trailing distribution excluding current bar.
    hist = a.atr_pct.shift(1)
    q20 = hist.rolling(200, min_periods=40).quantile(0.20)
    q75 = hist.rolling(200, min_periods=40).quantile(0.75)
    q90 = hist.rolling(200, min_periods=40).quantile(0.90)
    a["volatility_regime"] = np.select(
        [a.atr_pct <= q20, a.atr_pct >= q90, a.atr_pct >= q75],
        ["LOW", "EXTREME", "HIGH"], default="NORMAL")
    a["vol_ok"] = a.volume > a.vol_sma20
    a["long_score"] = (a.trend_up.astype(int) + (a.close > a.ema20).astype(int)
        + ((a.rsi >= 50)&(a.rsi <= 68)).astype(int) + (a.macd > a.macd_signal).astype(int)
        + a.vol_ok.astype(int) + (a.adx >= 18).astype(int))
    a["short_score"] = (a.trend_down.astype(int) + (a.close < a.ema20).astype(int)
        + ((a.rsi >= 32)&(a.rsi <= 50)).astype(int) + (a.macd < a.macd_signal).astype(int)
        + a.vol_ok.astype(int) + (a.adx >= 18).astype(int))
    # More selective in elevated volatility; no new entries in extreme volatility or non-trending regimes.
    threshold = np.where(a.volatility_regime.eq("HIGH"), 6, 5)
    eligible = a.volatility_regime.ne("EXTREME") & a.market_regime.isin(["UPTREND", "DOWNTREND"])
    a["signal"] = np.select([
        eligible & a.trend_up & (a.long_score >= threshold) & (a.adx >= 18),
        eligible & a.trend_down & (a.short_score >= threshold) & (a.adx >= 18)
    ], [1, -1], default=0)
    a["signal_label"] = np.select([a.signal == 1, a.signal == -1], ["LONG", "SHORT"], default="WAIT")
    a["entry_threshold"] = threshold
    return a

def _exit_fill_at_open(open_px, pos, fee_rate, slip_rate):
    # If a stop is gapped through, fill at the worse opening price; target gaps fill at open.
    side = pos["side"]
    if side == 1:
        if open_px <= pos["stop"]: raw, reason = open_px, "Stop Gap"
        elif open_px >= pos["target"]: raw, reason = open_px, "Target Gap"
        else: return None
    else:
        if open_px >= pos["stop"]: raw, reason = open_px, "Stop Gap"
        elif open_px <= pos["target"]: raw, reason = open_px, "Target Gap"
        else: return None
    fill = raw*(1-slip_rate if side == 1 else 1+slip_rate)
    return fill, reason

def run_backtest(sig, starting_cash, fee_pct, slip_pct, risk_pct, rr,
                 margin_cap_pct, leverage, mmr_pct, funding_8h_bps, coin_name, cooldown_bars=4):
    """Single-position isolated-margin futures simulation; conservative intrabar stop-first fills."""
    cash = float(starting_cash)
    fee, slip, mmr = fee_pct/100, slip_pct/100, mmr_pct/100
    funding_rate = funding_8h_bps/10000
    trades, equity_rows, pos = [], [], None
    peak, next_entry_bar = cash, 1
    for i in range(1, len(sig)):
        row, prev = sig.iloc[i], sig.iloc[i-1]
        ts = row.timestamp
        had_pos_at_open = pos is not None
        exited = False
        if pos is not None:
            gap_exit = _exit_fill_at_open(float(row.open), pos, fee, slip)
            if gap_exit:
                exit_fill, reason = gap_exit
            else:
                side = pos["side"]
                liq = pos["liq_price"]
                liq_hit = (row.low <= liq if side == 1 else row.high >= liq)
                stop_hit = (row.low <= pos["stop"] if side == 1 else row.high >= pos["stop"])
                target_hit = (row.high >= pos["target"] if side == 1 else row.low <= pos["target"])
                if stop_hit:
                    exit_fill, reason = pos["stop"]*(1-slip if side == 1 else 1+slip), "Stop Loss"
                elif liq_hit:
                    exit_fill, reason = liq*(1-slip if side == 1 else 1+slip), "Estimated Liquidation"
                elif target_hit:
                    exit_fill, reason = pos["target"]*(1-slip if side == 1 else 1+slip), "Take Profit"
                else:
                    exit_fill, reason = None, None
            if exit_fill is not None:
                gross = (exit_fill-pos["entry"])*pos["qty"]*pos["side"]
                exit_fee = abs(exit_fill*pos["qty"])*fee
                hours = max(0.0, (pd.Timestamp(ts)-pd.Timestamp(pos["time"])).total_seconds()/3600)
                funding_periods = int(hours//8)
                funding_cost = pos["entry_notional"]*funding_rate*funding_periods*pos["side"]
                net = gross-pos["entry_fee"]-exit_fee-funding_cost
                cash += gross-exit_fee-funding_cost
                trades.append({"coin":coin_name,"entry_time":pos["time"],"exit_time":ts,
                    "side":"LONG" if pos["side"]==1 else "SHORT","entry":pos["entry"],"exit":exit_fill,
                    "qty":pos["qty"],"leverage":leverage,"notional":pos["entry_notional"],
                    "pnl_gross":gross,"entry_fee":pos["entry_fee"],"exit_fee":exit_fee,
                    "funding_cost":funding_cost,"pnl_net":net,"reason":reason})
                pos, exited = None, True
                next_entry_bar = i+max(1, int(cooldown_bars))
        can_enter = (not had_pos_at_open and not exited and pos is None and i >= next_entry_bar)
        if can_enter:
            s = int(prev.signal) if pd.notna(prev.signal) else 0
            s_before = int(sig.iloc[i-2].signal) if i >= 2 and pd.notna(sig.iloc[i-2].signal) else 0
            fresh = s != 0 and s != s_before
            if fresh and pd.notna(prev.atr) and prev.atr > 0 and cash > 0:
                raw_entry = float(row.open)
                entry = raw_entry*(1+slip if s==1 else 1-slip)
                stop_dist = float(prev.atr)*1.5
                # Size for stop risk plus estimated round-trip execution costs.
                cost_per_unit = stop_dist + entry*(2*fee + 2*slip)
                risk_cash = cash*risk_pct/100
                qty_risk = risk_cash/cost_per_unit if cost_per_unit > 0 else 0
                max_notional = cash*(margin_cap_pct/100)*leverage
                qty_cap = max_notional/entry if entry > 0 else 0
                qty = min(qty_risk, qty_cap)
                notional = qty*entry
                entry_fee = notional*fee
                initial_margin = notional/leverage
                if qty > 0 and np.isfinite(qty) and initial_margin+entry_fee <= cash:
                    # Simplified isolated-margin liquidation estimate; deliberately conservative and disclosed.
                    liq_dist_pct = max(0.0, (1/leverage)-mmr)
                    liq = entry*(1-liq_dist_pct) if s==1 else entry*(1+liq_dist_pct)
                    cash -= entry_fee
                    pos = {"side":s,"entry":entry,"stop":entry-s*stop_dist,
                           "target":entry+s*stop_dist*rr,"qty":qty,"time":ts,
                           "entry_fee":entry_fee,"entry_notional":notional,
                           "initial_margin":initial_margin,"liq_price":liq}
        unreal = ((float(row.close)-pos["entry"])*pos["qty"]*pos["side"]) if pos else 0.0
        marked = cash+unreal
        peak = max(peak, marked)
        equity_rows.append({"timestamp":ts,"equity":marked,"drawdown_pct":(marked/peak-1)*100 if peak else 0.0})
    if pos is not None and len(sig):
        last = sig.iloc[-1]
        px = float(last.close)*(1-slip if pos["side"]==1 else 1+slip)
        gross = (px-pos["entry"])*pos["qty"]*pos["side"]
        exit_fee = abs(px*pos["qty"])*fee
        hours = max(0.0, (pd.Timestamp(last.timestamp)-pd.Timestamp(pos["time"])).total_seconds()/3600)
        funding_cost = pos["entry_notional"]*funding_rate*int(hours//8)*pos["side"]
        net = gross-pos["entry_fee"]-exit_fee-funding_cost
        cash += gross-exit_fee-funding_cost
        trades.append({"coin":coin_name,"entry_time":pos["time"],"exit_time":last.timestamp,
            "side":"LONG" if pos["side"]==1 else "SHORT","entry":pos["entry"],"exit":px,
            "qty":pos["qty"],"leverage":leverage,"notional":pos["entry_notional"],
            "pnl_gross":gross,"entry_fee":pos["entry_fee"],"exit_fee":exit_fee,
            "funding_cost":funding_cost,"pnl_net":net,"reason":"End of test"})
        if equity_rows:
            peak = max(peak, cash)
            equity_rows[-1]["equity"] = cash
            equity_rows[-1]["drawdown_pct"] = (cash/peak-1)*100 if peak else 0
    return pd.DataFrame(trades), pd.DataFrame(equity_rows), cash

def calc_metrics(trades, equity, starting_cash):
    final = float(equity.equity.iloc[-1]) if not equity.empty else float(starting_cash)
    wins = trades.loc[trades.pnl_net>0,"pnl_net"] if not trades.empty else pd.Series(dtype=float)
    losses = trades.loc[trades.pnl_net<0,"pnl_net"] if not trades.empty else pd.Series(dtype=float)
    pf = wins.sum()/abs(losses.sum()) if losses.sum()<0 else (float("inf") if wins.sum()>0 else 0.0)
    return {"Return %":(final/starting_cash-1)*100 if starting_cash else 0.0,
        "Win Rate %":float((trades.pnl_net>0).mean()*100) if len(trades) else 0.0,
        "Profit Factor":float(pf),"Max DD %":float(equity.drawdown_pct.min()) if not equity.empty else 0.0,
        "Trades":int(len(trades)),"Expectancy USDT":float(trades.pnl_net.mean()) if len(trades) else 0.0}

def directional_metrics(trades):
    rows = []
    for side in ("LONG", "SHORT"):
        t = trades[trades.side == side] if not trades.empty else pd.DataFrame()
        wins = t.loc[t.pnl_net > 0, "pnl_net"] if not t.empty else pd.Series(dtype=float)
        losses = t.loc[t.pnl_net < 0, "pnl_net"] if not t.empty else pd.Series(dtype=float)
        pf = wins.sum()/abs(losses.sum()) if losses.sum() < 0 else (float("inf") if wins.sum() > 0 else 0.0)
        rows.append({"Side": side, "Trades": len(t), "Win Rate %": (t.pnl_net.gt(0).mean()*100 if len(t) else 0.0),
                     "Profit Factor": pf, "Net PnL (USDT)": t.pnl_net.sum() if len(t) else 0.0})
    return pd.DataFrame(rows)

def show_metrics(m):
    cols=st.columns(len(m))
    for c,(k,v) in zip(cols,m.items()):
        c.metric(k,"∞" if isinstance(v,(float,np.floating)) and np.isinf(v) else f"{v:,.2f}")

def get_live_pair_data(name, days):
    d15,symbol=fetch_okx_history(name,"15m",days)
    # Build 1H from the same 15m source to enforce identical timestamps and completeness.
    d1h=make_hourly_from_15m(d15)
    if len(d1h)<220:
        raise ValueError(f"แท่ง 1H ที่ครบถ้วนมีเพียง {len(d1h)} แท่ง")
    return d15,d1h,symbol

tabs=st.tabs(["ตลาดและสัญญาณ","Backtest","Paper Trading","คู่มือ V7"])

with tabs[0]:
    st.subheader("OKX Futures Market Scanner")
    st.caption("ระบบเลือกสัญญา Swap ก่อน หากไม่มีจึงใช้ Spot OHLCV เป็นข้อมูลอ้างอิงเท่านั้น; ผลจำลองยังคงเป็น Futures-style")
    b1,b2=st.columns([1,3])
    with b1:
        scan_all=st.button("สแกน BTC / ETH / PI / HYPE",type="primary",use_container_width=True)
        load_one=st.button(f"โหลด {coin}",use_container_width=True)
    if scan_all or load_one:
        targets=list(COINS) if scan_all else [coin]
        rows=[]; progress=st.progress(0)
        for n,name in enumerate(targets,1):
            try:
                d15,d1h,symbol=get_live_pair_data(name,history_days)
                sig=build_signals(d15,d1h)
                st.session_state[f"v7_m15_{name}"]=d15
                st.session_state[f"v7_m1h_{name}"]=d1h
                st.session_state[f"v7_sig_{name}"]=sig
                last=sig.iloc[-1]
                rows.append({"Coin":name,"OKX instrument":symbol,"Signal":last.signal_label,
                    "Regime":last.market_regime,"Volatility":last.volatility_regime,"Score":int(max(last.long_score,last.short_score)),
                    "Threshold":int(last.entry_threshold),"RSI":round(float(last.rsi),1),"ADX":round(float(last.adx),1),
                    "Close":float(last.close),"Candle UTC":str(last.timestamp)})
            except Exception as e:
                rows.append({"Coin":name,"OKX instrument":"—","Signal":"NO DATA","Regime":"—","Volatility":"—",
                    "Score":"—","Threshold":"—","RSI":"—","ADX":"—","Close":"—","Candle UTC":str(e)})
            progress.progress(n/len(targets))
        st.session_state.v7_scan_rows=rows
    if "v7_scan_rows" in st.session_state:
        st.dataframe(pd.DataFrame(st.session_state.v7_scan_rows),use_container_width=True,hide_index=True)
    if f"v7_sig_{coin}" in st.session_state:
        sig=st.session_state[f"v7_sig_{coin}"]; last=sig.iloc[-1]
        c1,c2,c3,c4=st.columns(4)
        c1.metric("Signal",last.signal_label); c2.metric("Regime",last.market_regime)
        c3.metric("Score",f"{int(max(last.long_score,last.short_score))}/6")
        c4.metric("Volatility",last.volatility_regime)
        st.caption(f"{coin} | {last.timestamp} UTC | Close {last.close:,.8f}")
        fig=go.Figure(); fig.add_trace(go.Candlestick(x=sig.timestamp,open=sig.open,high=sig.high,low=sig.low,close=sig.close,name="15m"))
        fig.add_trace(go.Scatter(x=sig.timestamp,y=sig.ema20,name="EMA20")); fig.add_trace(go.Scatter(x=sig.timestamp,y=sig.ema50,name="EMA50"))
        fig.update_layout(height=460,xaxis_rangeslider_visible=False); st.plotly_chart(fig,use_container_width=True)
        st.dataframe(sig[["timestamp","close","ema20","ema50","rsi","macd","adx","market_regime","volatility_regime","long_score","short_score","signal_label"]].tail(30),use_container_width=True,hide_index=True)
    else: st.info("กดโหลดข้อมูลหรือสแกนตลาดก่อน")

with tabs[1]:
    st.subheader("Backtest — Adaptive Balanced V7")
    st.write("1H trend confirmation + 15m adaptive score; HIGH volatility requires 6/6, EXTREME volatility and RANGE/MIXED are filtered; next-bar-open execution; SL 1.5 ATR; TP by R/R.")
    uploaded=st.file_uploader("อัปโหลด CSV OHLCV 15m (ใช้กับเหรียญเดียวที่เลือก)",type=["csv"],key="v7_csv")
    bt_coins=st.multiselect("เลือกเหรียญที่ต้องการ Backtest",list(COINS),default=[coin],key="v7_bt_coins")
    use_okx=st.checkbox("ใช้ข้อมูล OKX ที่โหลดไว้ หรือดึงข้อมูลสาธารณะเมื่อยังไม่มีข้อมูล",value=True,key="v7_use_okx")
    if uploaded is not None and len(bt_coins) != 1:
        st.warning("เมื่ออัปโหลด CSV กรุณาเลือกเหรียญเพียง 1 เหรียญ")
    if bt_coins and (uploaded is None or len(bt_coins)==1):
        results=[]; all_trades=[]; eq_curves=[]
        for bt_coin in bt_coins:
            try:
                if uploaded is not None:
                    raw=normalize_ohlcv(pd.read_csv(uploaded))
                    uploaded.seek(0)
                elif use_okx:
                    if f"v7_m15_{bt_coin}" in st.session_state:
                        raw=st.session_state[f"v7_m15_{bt_coin}"].copy()
                    else:
                        with st.spinner(f"กำลังโหลดข้อมูล OKX: {bt_coin}..."):
                            raw, hourly_live, symbol = get_live_pair_data(bt_coin,history_days)
                        st.session_state[f"v7_m15_{bt_coin}"]=raw
                        st.session_state[f"v7_m1h_{bt_coin}"]=hourly_live
                else:
                    st.info(f"ยังไม่มีข้อมูลของ {bt_coin}; โหลดในแท็บตลาดและสัญญาณก่อน")
                    continue
                hourly=make_hourly_from_15m(raw)
                if len(hourly)<220:
                    st.warning(f"{bt_coin}: มีแท่ง 1H สมบูรณ์ {len(hourly)} แท่ง; ต้องมีอย่างน้อย 220")
                    continue
                sig=build_signals(raw,hourly)
                n=len(sig); i1=int(n*.60); i2=int(n*.80)
                segments={"Train 60%":sig.iloc[:i1].copy(),"Validation 20%":sig.iloc[i1:i2].copy(),"OOS 20%":sig.iloc[i2:].copy()}
                coin_rows=[]
                for label,part in segments.items():
                    part=part.reset_index(drop=True)
                    if not part.empty: part.loc[0,"signal"]=0
                    tr,eq,_=run_backtest(part,initial_cash,fee_pct,slippage_pct,risk_pct,rr,margin_cap_pct,leverage,mmr_pct,funding_8h_bps,bt_coin)
                    m=calc_metrics(tr,eq,initial_cash); m.update({"Coin":bt_coin,"Segment":label})
                    coin_rows.append(m)
                    if not tr.empty:
                        tr["coin"]=bt_coin; tr["segment"]=label; all_trades.append(tr)
                    if not eq.empty:
                        eq["coin_segment"]=f"{bt_coin} — {label}"; eq_curves.append(eq)
                results.extend(coin_rows)
                st.caption(f"{bt_coin}: {len(raw):,} แท่ง 15m | {len(hourly):,} แท่ง 1H | {raw.timestamp.iloc[0]} ถึง {raw.timestamp.iloc[-1]} UTC")
            except Exception as e:
                st.error(f"Backtest {bt_coin} ไม่สำเร็จ: {e}")
        if results:
            resdf=pd.DataFrame(results)[["Coin","Segment","Return %","Win Rate %","Profit Factor","Max DD %","Trades","Expectancy USDT"]]
            st.markdown("**ผลแยกตามเหรียญและช่วงเวลา — เงินทุนรีเซ็ตในแต่ละช่วง**")
            st.dataframe(resdf,use_container_width=True,hide_index=True)
            if eq_curves:
                eqall=pd.concat(eq_curves,ignore_index=True); fig=go.Figure()
                for label,g in eqall.groupby("coin_segment"):
                    fig.add_trace(go.Scatter(x=g.timestamp,y=g.equity,name=label))
                fig.update_layout(height=420,title="Equity Curve — independent coin/segment simulations")
                st.plotly_chart(fig,use_container_width=True)
            trades=pd.concat(all_trades,ignore_index=True) if all_trades else pd.DataFrame()
            if not trades.empty:
                st.markdown("**ประสิทธิภาพ Long / Short แยกกัน**")
                st.dataframe(directional_metrics(trades),use_container_width=True,hide_index=True)
            st.markdown("**รายการจำลองทั้งหมด**"); st.dataframe(trades,use_container_width=True,hide_index=True)
            st.download_button("ดาวน์โหลด Backtest CSV",trades.to_csv(index=False).encode("utf-8-sig"),file_name="v7_futures_backtest.csv",mime="text/csv")
            st.warning("แต่ละเหรียญ/ช่วงใช้เงินทุนตั้งต้นแยกกัน จึงไม่ใช่ผลพอร์ตหลายเหรียญแบบใช้เงินก้อนเดียว; Liquidation เป็นค่าประมาณ และ Funding เป็นสมมติฐาน ไม่ใช่ historical funding จาก OKX")
    else:
        st.info("เลือกอย่างน้อยหนึ่งเหรียญ หรืออัปโหลด CSV สำหรับเหรียญเดียว")

with tabs[2]:
    st.subheader("Paper Trading — Adaptive Balanced V7")
    st.caption("จำลองเท่านั้น ไม่มีคำสั่งซื้อขายจริง; ตรวจ SL/TP เมื่อผู้ใช้กดอัปเดตข้อมูล ไม่ทำงานเบื้องหลัง")
    if "v7_cash" not in st.session_state:
        st.session_state.v7_cash=float(initial_cash); st.session_state.v7_positions=[]; st.session_state.v7_log=[]
    p1,p2,p3=st.columns(3)
    p1.metric("Cash",f"{st.session_state.v7_cash:,.2f} USDT"); p2.metric("Open positions",len(st.session_state.v7_positions)); p3.metric("Closed trades",len(st.session_state.v7_log))
    live=st.session_state.get(f"v7_sig_{coin}")
    if live is not None:
        last=live.iloc[-1]
        st.write(f"{coin}: **{last.signal_label}** | {last.close:,.8f} | score {max(last.long_score,last.short_score)}/6 | {last.market_regime} / {last.volatility_regime}")
        if st.button("เปิดสถานะจำลองตามสัญญาณ",type="primary"):
            side=int(last.signal)
            if side==0 or pd.isna(last.atr) or last.atr<=0: st.warning("ไม่มีสัญญาณที่ผ่านเกณฑ์")
            elif any(p["coin"]==coin for p in st.session_state.v7_positions): st.warning("มีสถานะของเหรียญนี้อยู่แล้ว")
            else:
                entry=float(last.close)*(1+slippage_pct/100 if side==1 else 1-slippage_pct/100)
                dist=float(last.atr)*1.5; cash=st.session_state.v7_cash
                risk_cash=cash*risk_pct/100; cost_unit=dist+entry*(2*fee_pct/100+2*slippage_pct/100)
                qty_risk=risk_cash/cost_unit if cost_unit>0 else 0
                qty_cap=cash*(margin_cap_pct/100)*leverage/entry
                qty=min(qty_risk,qty_cap); notional=qty*entry; margin=notional/leverage; entry_fee=notional*fee_pct/100
                total_margin=sum(p["margin"] for p in st.session_state.v7_positions)
                liq_pct=max(0,(1/leverage)-(mmr_pct/100)); liq=entry*(1-liq_pct) if side==1 else entry*(1+liq_pct)
                if qty<=0 or margin+entry_fee>cash or total_margin+margin>cash*(margin_cap_pct/100): st.error("วงเงิน Margin ไม่เพียงพอ")
                else:
                    st.session_state.v7_cash-=entry_fee
                    st.session_state.v7_positions.append({"coin":coin,"side":"LONG" if side==1 else "SHORT","direction":side,"entry":entry,"stop":entry-side*dist,"target":entry+side*dist*rr,"qty":qty,"notional":notional,"margin":margin,"leverage":leverage,"liq_price":liq,"entry_fee":entry_fee,"opened":datetime.now(timezone.utc).isoformat(),"last_checked":str(last.timestamp)})
                    st.success("เปิดสถานะจำลองแล้ว"); st.rerun()
    else: st.info("โหลดข้อมูลและสัญญาณของเหรียญก่อน")

    if st.button("อัปเดตข้อมูลและตรวจสอบ SL / TP ของสถานะทั้งหมด"):
        if not st.session_state.v7_positions:
            st.info("ยังไม่มีสถานะเปิด")
        else:
            for name in sorted({p["coin"] for p in st.session_state.v7_positions}):
                try:
                    d15,d1h,symbol=get_live_pair_data(name,history_days)
                    sig=build_signals(d15,d1h)
                    st.session_state[f"v7_m15_{name}"]=d15; st.session_state[f"v7_m1h_{name}"]=d1h; st.session_state[f"v7_sig_{name}"]=sig
                except Exception as e:
                    st.warning(f"อัปเดต {name} ไม่สำเร็จ: {e}")
            remaining=[]
            for pos in st.session_state.v7_positions:
                sig=st.session_state.get(f"v7_sig_{pos['coin']}")
                if sig is None or sig.empty:
                    remaining.append(pos); continue
                side=pos["direction"]; reason=None; raw_exit=None; exit_ts=None
                pending=sig[sig.timestamp > pd.to_datetime(pos.get("last_checked"), utc=True)]
                for _, bar in pending.iterrows():
                    ts=str(bar.timestamp)
                    if side==1 and bar.open <= pos["stop"]: raw_exit=float(bar.open); reason="Stop Gap"
                    elif side==-1 and bar.open >= pos["stop"]: raw_exit=float(bar.open); reason="Stop Gap"
                    elif side==1 and bar.open >= pos["target"]: raw_exit=float(bar.open); reason="Target Gap"
                    elif side==-1 and bar.open <= pos["target"]: raw_exit=float(bar.open); reason="Target Gap"
                    else:
                        stop_hit=(bar.low<=pos["stop"] if side==1 else bar.high>=pos["stop"])
                        target_hit=(bar.high>=pos["target"] if side==1 else bar.low<=pos["target"])
                        liq_hit=(bar.low<=pos["liq_price"] if side==1 else bar.high>=pos["liq_price"])
                        if stop_hit: raw_exit=pos["stop"]; reason="Stop Loss"
                        elif liq_hit: raw_exit=pos["liq_price"]; reason="Estimated Liquidation"
                        elif target_hit: raw_exit=pos["target"]; reason="Take Profit"
                    if raw_exit is not None:
                        exit_ts=ts; break
                    pos["last_checked"]=ts
                if raw_exit is None:
                    remaining.append(pos); continue
                fill=raw_exit*(1-slippage_pct/100 if side==1 else 1+slippage_pct/100)
                gross=(fill-pos["entry"])*pos["qty"]*side; exit_fee=abs(fill*pos["qty"])*fee_pct/100
                hours=max(0,(pd.Timestamp(exit_ts)-pd.Timestamp(pos["opened"])).total_seconds()/3600)
                funding=pos["notional"]*(funding_8h_bps/10000)*int(hours//8)*side
                net=gross-pos["entry_fee"]-exit_fee-funding
                st.session_state.v7_cash+=gross-exit_fee-funding
                st.session_state.v7_log.append({**pos,"exit":fill,"pnl_gross":gross,"exit_fee":exit_fee,"funding_cost":funding,"pnl_net":net,"reason":reason,"closed":exit_ts})
            st.session_state.v7_positions=remaining
            st.success("ตรวจสอบแท่งราคาที่ปิดสมบูรณ์แล้ว"); st.rerun()

    if st.session_state.v7_positions:
        st.markdown("**สถานะเปิด**")
        st.dataframe(pd.DataFrame(st.session_state.v7_positions),use_container_width=True,hide_index=True)
        for i,p in enumerate(list(st.session_state.v7_positions)):
            sig=st.session_state.get(f"v7_sig_{p['coin']}")
            default_px=float(sig.iloc[-1].close) if sig is not None and not sig.empty else float(p["entry"])
            px=st.number_input(f"ราคาปิดจำลอง — {p['coin']}",min_value=0.00000001,value=default_px,format="%.8f",key=f"v7_px_{i}")
            if st.button(f"ปิดสถานะ {p['coin']}",key=f"v7_close_{i}"):
                gross=(px-p["entry"])*p["qty"]*p["direction"]; exit_fee=px*p["qty"]*fee_pct/100
                slip_cost=(p["entry"]+px)*p["qty"]*slippage_pct/100
                hours=max(0,(datetime.now(timezone.utc)-datetime.fromisoformat(p["opened"])).total_seconds()/3600)
                funding=p["notional"]*(funding_8h_bps/10000)*int(hours//8)*p["direction"]
                net=gross-p["entry_fee"]-exit_fee-slip_cost-funding
                st.session_state.v7_cash+=gross-exit_fee-slip_cost-funding
                st.session_state.v7_log.append({**p,"exit":float(px),"pnl_gross":gross,"exit_fee":exit_fee,"slippage_cost":slip_cost,"funding_cost":funding,"pnl_net":net,"reason":"Manual close","closed":datetime.now(timezone.utc).isoformat()})
                st.session_state.v7_positions.pop(i); st.success(f"ปิดสถานะจำลอง | Net PnL {net:,.4f} USDT"); st.rerun()
    if st.session_state.v7_log:
        logdf=pd.DataFrame(st.session_state.v7_log); st.markdown("**ประวัติ Paper Trading**"); st.dataframe(logdf,use_container_width=True,hide_index=True)
        st.download_button("ดาวน์โหลด Paper Trading CSV",logdf.to_csv(index=False).encode("utf-8-sig"),file_name="v7_paper_trading.csv",mime="text/csv")
    if st.button("รีเซ็ตบัญชีจำลอง V7"):
        st.session_state.v7_cash=float(initial_cash); st.session_state.v7_positions=[]; st.session_state.v7_log=[]; st.rerun()

with tabs[3]:
    st.subheader("คู่มือ V7 — Adaptive Balanced")
    st.markdown("""
### Adaptive Balanced Rules
- **Direction:** ใช้ EMA50/EMA200 และ ADX บน 1H ที่ปิดสมบูรณ์เพื่อยืนยันแนวโน้ม
- **Entry:** 15m score จาก 6 เงื่อนไข: trend, EMA20, RSI, MACD, volume และ ADX
- **Adaptive volatility:** ใช้ ATR% เทียบกับ rolling quantiles 200 แท่ง โดยคำนวณ quantile จากแท่งก่อนหน้าเท่านั้น; HIGH ต้องได้ 6/6, NORMAL/LOW ต้องได้ 5/6, EXTREME งดเปิดสถานะใหม่
- **Market regime:** เทรดเฉพาะ UPTREND/DOWNTREND; RANGE/MIXED เป็น WAIT
- **Execution:** ใช้สัญญาณแท่งปิดเข้าแท่งถัดไปที่ Open; gap-aware exits; หาก SL และ TP แตะในแท่งเดียวกันให้ SL มาก่อน
- **Risk:** SL = 1.5 ATR; TP ตาม Risk/Reward; คำนวณขนาดสถานะจาก risk และจำกัด margin
- **Evaluation:** Train 60% / Validation 20% / OOS 20%; แสดงผล Long/Short แยกกัน; แต่ละเหรียญและแต่ละช่วงรีเซ็ตทุนแยกกัน
- **Paper Trading:** อัปเดต/ตรวจ SL/TP เมื่อผู้ใช้กดปุ่มเท่านั้น ไม่มี background worker และข้อมูล session อาจหายเมื่อ session รีเซ็ต; ดาวน์โหลด CSV เพื่อเก็บประวัติ

### ข้อจำกัดสำคัญ
- เป็น rule-based simulator ไม่ใช่ Machine Learning และไม่รับประกันกำไรหรือ win rate
- Liquidation เป็นสูตรประมาณการ ไม่ใช่ OKX risk engine
- Funding เป็นค่าที่ผู้ใช้กำหนด ไม่ใช่ historical funding feed
- หากใช้ Spot OHLCV เป็น fallback จะเป็นเพียง proxy ราคา ไม่ได้หมายความว่า Spot รองรับ Short
- Backtest หลายเหรียญทำเป็นการทดสอบแยกทุน ไม่ใช่พอร์ตหลายเหรียญที่ใช้เงินทุนร่วมกัน
- ไม่มี API key, private endpoint, wallet access หรือ real order execution
""")

st.divider(); st.caption(f"AI Crypto Quant Analyst {APP_VERSION} | Educational simulation only | OKX public data")
