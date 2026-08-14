import streamlit as st
import numpy as np
import pandas as pd
import yfinance as yf
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
import plotly.graph_objects as go

st.set_page_config(page_title="Multi-Market Price Predictor", page_icon="📈", layout="wide")

MARKETS = {
    "Stocks": ["AAPL", "MSFT", "TSLA", "NVDA", "AMZN"],
    "Crypto": ["BTC-USD", "ETH-USD", "SOL-USD", "BNB-USD"],
    "Forex": ["EURUSD=X", "GBPUSD=X", "USDJPY=X", "USDCHF=X"],
    "Commodities": ["GC=F", "SI=F", "CL=F"],
    "Indices": ["^GSPC", "^DJI", "^IXIC", "^N225"],
}

@st.cache_data(ttl=900)
def load_data(symbol, period="5y"):
    df = yf.download(symbol, period=period, interval="1d", auto_adjust=True, progress=False)
    if df.empty:
        return pd.DataFrame()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df[["Open", "High", "Low", "Close", "Volume"]].dropna()
    return df

def make_features(df, horizon):
    x = df.copy()
    x["return_1"] = x["Close"].pct_change()
    x["return_5"] = x["Close"].pct_change(5)
    x["ma_5"] = x["Close"].rolling(5).mean()
    x["ma_20"] = x["Close"].rolling(20).mean()
    x["ma_50"] = x["Close"].rolling(50).mean()
    x["vol_20"] = x["return_1"].rolling(20).std()
    x["range"] = (x["High"] - x["Low"]) / x["Close"]
    x["target"] = x["Close"].shift(-horizon)
    return x.dropna()

def train_predict(df, horizon):
    features = ["Open","High","Low","Close","Volume","return_1","return_5",
                "ma_5","ma_20","ma_50","vol_20","range"]
    data = make_features(df, horizon)
    if len(data) < 180:
        raise ValueError("Not enough historical data.")
    split = int(len(data) * 0.8)
    train, test = data.iloc[:split], data.iloc[split:]
    model = RandomForestRegressor(
        n_estimators=300, max_depth=12, min_samples_leaf=3,
        random_state=42, n_jobs=-1
    )
    model.fit(train[features], train["target"])
    pred_test = model.predict(test[features])
    mae = mean_absolute_error(test["target"], pred_test)

    latest = data.iloc[[-1]]
    prediction = float(model.predict(latest[features])[0])
    current = float(df["Close"].iloc[-1])
    change = (prediction / current - 1) * 100
    confidence = max(0, min(95, 100 * (1 - mae / current)))

    return prediction, current, change, confidence, mae, test.index, test["target"], pred_test

st.title("📈 Multi-Market Price Predictor")
st.caption("Educational prototype — predictions are model estimates, not financial advice.")

with st.sidebar:
    market = st.selectbox("Market", list(MARKETS))
    symbol = st.selectbox("Asset", MARKETS[market])
    horizon = st.selectbox("Prediction horizon", [1, 3, 7, 14, 30], index=2)
    period = st.selectbox("Historical data", ["1y", "2y", "5y", "10y"], index=2)
    run = st.button("🔮 Predict", type="primary", use_container_width=True)

if run:
    with st.spinner("Downloading market data and training model..."):
        df = load_data(symbol, period)
        if df.empty:
            st.error("No market data was returned. Try another asset.")
            st.stop()
        try:
            prediction, current, change, confidence, mae, dates, actual, backtest = train_predict(df, horizon)
        except Exception as e:
            st.error(str(e))
            st.stop()

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Current price", f"{current:,.4f}")
    c2.metric(f"Predicted ({horizon}d)", f"{prediction:,.4f}", f"{change:+.2f}%")
    c3.metric("Model confidence*", f"{confidence:.0f}%")
    c4.metric("Backtest MAE", f"{mae:,.4f}")

    direction = "🟢 UP" if change > 0 else "🔴 DOWN" if change < 0 else "⚪ FLAT"
    st.subheader(f"Signal: {direction}")

    fig = go.Figure()
    fig.add_trace(go.Candlestick(
        x=df.index, open=df["Open"], high=df["High"],
        low=df["Low"], close=df["Close"], name="Price"
    ))
    fig.update_layout(height=500, xaxis_rangeslider_visible=False)
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Backtest: predicted vs actual")
    bt = pd.DataFrame({"Actual": actual.values, "Predicted": backtest}, index=dates)
    st.line_chart(bt)

    st.info("*Confidence is a simple prototype score based on historical backtest error. It is NOT a probability that the prediction will be correct.")

else:
    st.markdown("""
### How to use
1. Choose a market.
2. Choose an asset.
3. Choose how many days ahead to predict.
4. Press **Predict**.

The prototype downloads historical prices, creates technical features, trains a Random Forest model, backtests it on the most recent 20% of data, and produces a forecast.
""")
