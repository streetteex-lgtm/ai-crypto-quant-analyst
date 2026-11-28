# AI Crypto Quant Analyst V2

Dashboard สำหรับวิเคราะห์ตลาดและจำลองกลยุทธ์ Crypto แบบ Day Trading

## ความสามารถ
- เหรียญที่ตั้งค่าไว้: BTC, ETH, PI, HYPE (คู่ USDT บน OKX; หากไม่มีตลาดสำหรับเหรียญใด แอปจะแจ้งข้อผิดพลาด)
- ดึง OHLCV สาธารณะ 15m และ 1H จาก OKX ผ่าน CCXT
- Technical indicators: EMA 20/50/200, RSI 14, MACD, ATR 14, Volume SMA20
- Strategy B: ใช้แนวโน้ม 1H เป็นตัวกรอง และคะแนนสัญญาณ 15m อย่างน้อย 4/5
- Backtest พร้อมค่าธรรมเนียม, slippage, ATR stop, risk sizing และ equity curve
- Paper Trading แบบ session-only ไม่มีการส่งคำสั่งเงินจริง

## ติดตั้งในเครื่อง
```bash
python -m pip install -r requirements.txt
streamlit run app.py
```

## Deploy บน Streamlit Community Cloud
- Repository: เลือก repository ของคุณ
- Branch: `main`
- Main file path: `app.py`

## รูปแบบ CSV
ต้องมีคอลัมน์:
`timestamp, open, high, low, close, volume`

`timestamp` ควรเป็นเวลา ISO 8601 หรือค่าที่ pandas อ่านได้ และข้อมูลควรเรียงตามเวลา

## ข้อจำกัดที่ควรทราบ
- Signal engine เป็น rule-based scoring ไม่ใช่โมเดล Machine Learning ที่ผ่านการฝึก
- ข้อมูลตลาดมาจาก public endpoint และอาจล่าช้าหรือมีข้อจำกัดด้าน rate limit
- Paper Trading เก็บข้อมูลใน Streamlit session เท่านั้น อาจหายเมื่อ session รีสตาร์ต/แอปพัก จึงควรดาวน์โหลด CSV เก็บไว้
- Backtest จาก CSV จะสร้างแท่ง 1H ด้วยการ resample จากข้อมูล 15m เพื่อให้ทดสอบได้ในไฟล์เดียว
- ผล Backtest ไม่รับประกันผลในอนาคต ควรตรวจสอบ out-of-sample, walk-forward, slippage และ liquidity ก่อนนำแนวคิดไปใช้จริง
- ไม่มี private API key และไม่มีฟังก์ชันส่งคำสั่งซื้อขายจริง
