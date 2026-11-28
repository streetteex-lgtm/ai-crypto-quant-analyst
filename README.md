# AI Crypto Quant Analyst V3

Dashboard สำหรับศึกษา วิเคราะห์ และจำลองกลยุทธ์ Crypto แบบ Day Trading

## ความสามารถ
- BTC, ETH, PI, HYPE (ตรวจสอบคู่ USDT บน OKX ก่อนใช้งาน)
- OHLCV สาธารณะจาก OKX ผ่าน CCXT: 15m และ 1H
- EMA20/50/200, RSI14, MACD, ATR14, ADX14, Volume SMA20
- Market Regime: UPTREND / DOWNTREND / RANGE / MIXED
- Balanced Strategy B แบบ Rule-based: คะแนน 5/6 และยืนยันทิศทาง 1H
- Backtest รวมค่าธรรมเนียม, slippage, risk sizing, exposure cap, SL/TP, equity curve
- แสดงผลรวมและ Out-of-sample 30% ท้ายของชุดข้อมูล
- Paper Trading จำลอง LONG/SHORT, ปิดสถานะ, บันทึกและดาวน์โหลด CSV
- ไม่มี private API และไม่มีการส่งคำสั่งซื้อขายจริง

## ติดตั้งในเครื่อง
```bash
python -m pip install -r requirements.txt
streamlit run app.py
```

## Deploy บน Streamlit Community Cloud
- Repository: เลือก repository ของคุณ
- Branch: `main`
- Main file path: `app.py`
- Runtime: Python 3.11 หรือ 3.12 แนะนำ

## รูปแบบ CSV
ต้องมีคอลัมน์ `timestamp, open, high, low, close, volume`
ใช้เวลา ISO 8601 หรือรูปแบบที่ pandas อ่านได้ และเรียงตามเวลา (ระบบจะ sort ให้อัตโนมัติ)

## สมมติฐาน Backtest
- สัญญาณจากแท่งที่ปิดแล้ว เข้า ณ ราคาเปิดแท่ง 15m ถัดไป
- ใช้เฉพาะแท่ง 1H ที่ปิดแล้วในการยืนยันทิศทาง
- SL = 1.5 ATR; TP = Risk/Reward ที่ผู้ใช้ตั้ง
- หากแท่งเดียวแตะทั้ง SL และ TP ให้ถือว่า SL เกิดก่อน (สมมติฐานแบบ conservative)
- หัก fee และ slippage ทั้งขาเข้าและขาออก
- จำกัด notional exposure ตามค่าที่ตั้ง
- OOS คือ 30% สุดท้ายตามเวลา ไม่ได้ใช้ปรับค่ากลยุทธ์

## ข้อจำกัด
- Rule-based scoring ไม่ใช่ Machine Learning และไม่มีการรับประกัน Win Rate/กำไร
- Public OHLCV อาจมี rate limit; เหรียญบางตัวอาจไม่มีคู่ USDT บน OKX
- Paper Trading ใช้ Streamlit session; ข้อมูลอาจหายเมื่อ session รีสตาร์ต ควรดาวน์โหลด CSV เก็บไว้
- ใช้เพื่อการศึกษาและจำลองเท่านั้น ไม่ใช่คำแนะนำการลงทุน
