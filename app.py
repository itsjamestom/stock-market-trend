"""
Stock Market Trend Prediction - Flask Backend
"""

from flask import Flask, render_template, request, jsonify
import yfinance as yf
import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score
import warnings
warnings.filterwarnings("ignore")

app = Flask(__name__)


def resolve_ticker(raw: str):
    """Try bare ticker, then .NS, then .BO until data is found."""
    candidates = [raw]
    if "." not in raw:
        candidates = [raw + ".NS", raw + ".BO", raw]

    for sym in candidates:
        t = yf.Ticker(sym)
        hist = t.history(period="3y", auto_adjust=True)
        if not hist.empty and len(hist) >= 100:
            print(f"[INFO] Resolved '{raw}' -> '{sym}'", flush=True)
            return sym, t, hist

    raise ValueError(
        f"No data found for '{raw}'. "
        "For NSE stocks just type the name (BEL, COALINDIA, AXISBANK) — "
        "we will add .NS automatically. US stocks need no suffix (AAPL, TSLA)."
    )


def compute_rsi(series, period=14):
    delta = series.diff()
    gain  = delta.clip(lower=0).rolling(period).mean()
    loss  = (-delta.clip(upper=0)).rolling(period).mean()
    return 100 - 100 / (1 + gain / (loss + 1e-10))


def prepare_features(df):
    df = df.copy()
    df["Return"] = df["Close"].pct_change()
    df["MA10"] = df["Close"].rolling(10).mean()
    df["MA20"] = df["Close"].rolling(20).mean()
    df["RSI"] = compute_rsi(df["Close"])
    df["Volatility"] = df["Return"].rolling(20).std()
    df["Target"] = (df["Return"].shift(-1) > 0).astype(int)
    df.dropna(inplace=True)
    return df


def predict_stock(raw_ticker: str) -> dict:
    raw_ticker = raw_ticker.strip().upper()
    resolved, ticker_obj, raw_hist = resolve_ticker(raw_ticker)

    # Company info
    info = {}
    try:
        info = ticker_obj.info or {}
    except Exception:
        pass

    company_name = info.get("longName") or info.get("shortName") or resolved
    sector       = info.get("sector", "—")
    market_cap   = info.get("marketCap")

    base_sym = resolved.split(".")[0]
    if resolved.endswith(".NS"):
        exchange_link = f"https://www.nseindia.com/get-quotes/equity?symbol={base_sym}"
    elif resolved.endswith(".BO"):
        exchange_link = f"https://www.bseindia.com/stock-share-price/{base_sym.lower()}"
    else:
        exchange_link = f"https://finance.yahoo.com/quote/{resolved}"

    if isinstance(raw_hist.columns, pd.MultiIndex):
        raw_hist.columns = raw_hist.columns.get_level_values(0)

    df = prepare_features(raw_hist)
    if len(df) < 60:
        raise ValueError("Insufficient historical data after feature engineering.")

    feature_cols = ["MA10", "MA20", "RSI", "Return", "Volatility"]
    X = df[feature_cols].values
    y = df["Target"].values

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)
    scaler = StandardScaler()
    X_tr = scaler.fit_transform(X_train)
    X_te = scaler.transform(X_test)

    lr = LogisticRegression(max_iter=500)
    lr.fit(X_tr, y_train)
    lr_acc = accuracy_score(y_test, lr.predict(X_te))

    rf = RandomForestClassifier(n_estimators=100, random_state=42)
    rf.fit(X_tr, y_train)
    rf_acc = accuracy_score(y_test, rf.predict(X_te))

    # Print ML info to terminal 
    print(f"\n{'='*52}", flush=True)
    print(f"  {resolved} — {company_name}", flush=True)
    print(f"  Logistic Regression accuracy : {lr_acc*100:.1f}%", flush=True)
    print(f"  Random Forest accuracy       : {rf_acc*100:.1f}%", flush=True)
    print(f"  (Random Forest used for prediction)", flush=True)
    print(f"{'='*52}\n", flush=True)

    latest      = scaler.transform(X[[-1]])
    prediction  = rf.predict(latest)[0]
    probability = rf.predict_proba(latest)[0]

    latest_vol = float(df["Volatility"].iloc[-1])
    low_t      = df["Volatility"].quantile(0.33)
    high_t     = df["Volatility"].quantile(0.67)
    vol_level  = "Low" if latest_vol <= low_t else ("High" if latest_vol > high_t else "Medium")

    current_price = float(df["Close"].iloc[-1])
    recent_high   = float(df["Close"].rolling(252).max().iloc[-1])
    recent_low    = float(df["Close"].rolling(252).min().iloc[-1])
    near_high     = current_price >= 0.95 * recent_high
    pct_from_high = round((current_price / recent_high - 1) * 100, 1)
    pct_from_low  = round((current_price / recent_low  - 1) * 100, 1)

    trend_label = "Uptrend" if prediction == 1 else "Downtrend"
    if prediction == 1 and vol_level == "Low":
        recommendation, rec_class = "Safe to Enter", "safe"
    elif prediction == 0 or vol_level == "High":
        recommendation, rec_class = "High Risk – Avoid", "danger"
    else:
        recommendation, rec_class = "Proceed with Caution", "caution"

    history = (
        df[["Close", "MA10", "MA20"]].tail(60)
        .reset_index()
        .rename(columns={"Date": "date", "Close": "close", "MA10": "ma10", "MA20": "ma20"})
    )
    history["date"] = history["date"].astype(str)

    if market_cap:
        if market_cap >= 1e12:
            mc_str = f"₹{market_cap/1e12:.2f}T"
        elif market_cap >= 1e9:
            mc_str = f"₹{market_cap/1e9:.1f}B"
        else:
            mc_str = f"₹{market_cap/1e6:.0f}M"
    else:
        mc_str = "—"

    return {
        "ticker":         resolved,
        "company_name":   company_name,
        "sector":         sector,
        "market_cap":     mc_str,
        "exchange_link":  exchange_link,
        "current_price":  round(current_price, 2),
        "trend":          trend_label,
        "confidence":     round(float(max(probability)) * 100, 1),
        "volatility":     vol_level,
        "volatility_pct": round(latest_vol * 100, 3),
        "recommendation": recommendation,
        "rec_class":      rec_class,
        "near_high":      near_high,
        "pct_from_high":  pct_from_high,
        "pct_from_low":   pct_from_low,
        "chart_data":     history.to_dict(orient="records"),
        "rsi":            round(float(df["RSI"].iloc[-1]), 1),
        "ma10":           round(float(df["MA10"].iloc[-1]), 2),
        "ma20":           round(float(df["MA20"].iloc[-1]), 2),
    }


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    ticker = request.form.get("ticker", "").strip()
    if not ticker:
        return jsonify({"error": "Please enter a stock ticker."}), 400
    try:
        return jsonify(predict_stock(ticker))
    except ValueError as e:
        return jsonify({"error": str(e)}), 422
    except Exception as e:
        return jsonify({"error": f"Unexpected error: {str(e)}"}), 500


if __name__ == "__main__":
    app.run(debug=True)
