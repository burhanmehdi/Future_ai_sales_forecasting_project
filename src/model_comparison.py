from sklearn.metrics import mean_absolute_error
import numpy as np

def evaluate(actual, predicted):

    mae = mean_absolute_error(actual, predicted)
    rmse = np.sqrt(((actual - predicted)**2).mean())

    return {
        "MAE":mae,
        "RMSE":rmse
    }