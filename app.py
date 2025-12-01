import streamlit as st
from utils import load_data, prepare_data
from model import train_model, predict_next_day
from datetime import datetime

st.set_page_config(page_title="📈 Stock Price Predictor", layout="centered")
st.title("📉 LSTM Stock Price Prediction App")

# Input widgets
ticker = st.text_input("Enter Stock Ticker (e.g., AAPL)", value="AAPL")
start = st.date_input("Start Date", datetime(2015, 1, 1))
end = st.date_input("End Date", datetime.today())

if st.button("Train & Predict"):
    with st.spinner("Downloading stock data..."):
        df = load_data(ticker, start, end)
    if df.empty:
        st.error("No data found for this ticker and date range.")
    else:
        st.line_chart(df['Close'])
        
        with st.spinner("Preparing data..."):
            X, y, scaler = prepare_data(df)
        with st.spinner("Training LSTM model..."):
            model = train_model(X, y)
        
        st.success("Model trained successfully!")
        
        with st.spinner("Predicting next day's closing price..."):
            predicted_price = predict_next_day(model, X[-1], scaler)
        
        st.success(f"Predicted next day closing price: ${predicted_price:.2f}")
