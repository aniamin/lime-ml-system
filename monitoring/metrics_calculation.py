"""
Compute and persist model performance metrics.

This script joins actual demand with predictions for a given day
and calculates regression metrics.  Results can be written to a
database or exported to a monitoring dashboard.
"""

import pandas as pd
from typing import Dict, Any


def evaluate_daily_metrics(actuals: pd.DataFrame, forecasts: pd.DataFrame) -> Dict[str, float]:
    """
    Evaluate daily metrics between actuals and forecasts.

    Args:
        actuals: DataFrame with columns [city_id, zone_id, time_bucket, y]
        forecasts: DataFrame with columns [city_id, zone_id, time_bucket, y_pred]

    Returns:
        Dictionary of metrics (MAE, RMSE, MAPE, SMAPE)
    """
    df = pd.merge(actuals, forecasts, on=["city_id", "zone_id", "time_bucket"], how="inner")
    y_true = df["y"]
    y_pred = df["y_pred"]
    import numpy as np
    mae = float(np.mean(np.abs(y_pred - y_true)))
    rmse = float(np.sqrt(np.mean((y_pred - y_true) ** 2)))
    mape = float(100 * np.mean(np.abs((y_pred - y_true) / (y_true + 1e-8))))
    smape = float(100 * np.mean(2 * np.abs(y_pred - y_true) / (np.abs(y_true) + np.abs(y_pred) + 1e-8)))
    return {"MAE": mae, "RMSE": rmse, "MAPE": mape, "SMAPE": smape}