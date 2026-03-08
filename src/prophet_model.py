from prophet import Prophet
import pandas as pd

def train_prophet(df):

    prophet_df = df[['date','sales']].rename(columns={
        'date':'ds',
        'sales':'y'
    })

    model = Prophet(
        yearly_seasonality=True,
        weekly_seasonality=True,
        daily_seasonality=False
    )

    model.fit(prophet_df)

    return model

def forecast_prophet(model, periods=30):

    future = model.make_future_dataframe(periods=periods)

    forecast = model.predict(future)

    return forecast