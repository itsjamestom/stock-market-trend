# Stock Market Trend Predictor 📈

A Flask mini-app that predicts stock trends using Machine Learning (Logistic Regression + Random Forest).

## Project Structure

```
project/
├── app.py                  
├── requirements.txt        
├── templates/
│   └── index.html          
└── static/
    └── style.css           
```

## Setup & Run

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run the app
python app.py

# 3. Open in browser
http://127.0.0.1:5000
```

## Features

- **Data**: 3 years of historical OHLCV data via yfinance
- **Feature Engineering**: MA10, MA20, RSI, Daily Returns, Volatility (rolling σ)
- **Models**: Logistic Regression + Random Forest (RF used for prediction)
- **Output**: Trend, Volatility level, Risk recommendation, 30-day chart
- **Decision Logic**:
  - Uptrend + Low Volatility → ✅ Safe to Enter
  - Downtrend OR High Volatility → 🚫 High Risk – Avoid
  - Otherwise → ⚠️ Proceed with Caution
  - Price near 52-week high → Overbought warning shown

## Example Tickers

- Indian: `RELIANCE.NS`, `TCS.NS`, `INFY.NS`, `HDFCBANK.NS`
- US: `AAPL`, `MSFT`, `TSLA`, `GOOGL`
