from src.feature_engineering import load_data, add_time_features
from src.arima_model import train_arima, forecast_arima
from src.prophet_model import train_prophet, forecast_prophet

def run_pipeline():

    df = load_data("data/sales_data.csv")

    df = add_time_features(df)

    # ARIMA
    arima_model = train_arima(df['sales'])
    arima_forecast = forecast_arima(arima_model,30)

    # Prophet
    prophet_model = train_prophet(df)
    prophet_forecast = forecast_prophet(prophet_model,30)

    return {
        "arima_forecast": arima_forecast,
        "prophet_forecast": prophet_forecast
    }