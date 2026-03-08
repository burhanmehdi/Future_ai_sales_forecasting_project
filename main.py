from pipeline.ml_pipeline import run_pipeline

def main():

    results = run_pipeline()

    print("ARIMA Forecast")
    print(results["arima_forecast"])

    print("\nProphet Forecast")
    print(results["prophet_forecast"].tail())

if __name__ == "__main__":
    main()