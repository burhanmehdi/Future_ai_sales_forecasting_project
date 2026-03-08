import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import streamlit as st
import pandas as pd
from src.feature_engineering import load_data
from src.prophet_model import train_prophet, forecast_prophet

st.title("AI Sales Forecast Dashboard")

df = load_data("data/sales_data.csv")

st.subheader("Historical Sales")
st.line_chart(df.set_index("date")["sales"])

model = train_prophet(df)
forecast = forecast_prophet(model,30)

forecast_df = forecast[['ds','yhat']].tail(30).set_index("ds")

st.subheader("30 Day Forecast")
st.line_chart(forecast_df)