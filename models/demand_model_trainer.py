"""
Model training script for demand forecasting.

This script trains a LightGBM model on historical demand data and logs
metrics and artifacts via MLflow.  It can be run as a CLI or
imported as a module.  Configuration values are read from
`config/training_config.yml`.
"""

from typing import Tuple
import yaml
import os
import mlflow

import pandas as pd
from lightgbm import LGBMRegressor

from features.demand_features import build_demand_features


def load_training_config() -> dict:
    config_path = os.path.join(os.path.dirname(__file__), "..", "config", "training_config.yml")
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def train_demand_model(start_date: str, end_date: str) -> Tuple[LGBMRegressor, dict]:
    """
    Train a LightGBM model for demand forecasting.

    Args:
        start_date: inclusive start date
        end_date: exclusive end date

    Returns:
        Tuple of (fitted model, metrics dict)
    """
    cfg = load_training_config()
    df = build_demand_features(start_date, end_date, for_training=True)
    feature_cols = [c for c in df.columns if c not in ["y", "city_id", "zone_id", "time_bucket"]]
    X = df[feature_cols]
    y = df["y"]

    # Split by time (simple holdout); use cfg for actual logic
    split_ratio = cfg.get("validation_split", 0.8)
    split_idx = int(len(df) * split_ratio)
    X_train, y_train = X.iloc[:split_idx], y.iloc[:split_idx]
    X_val, y_val = X.iloc[split_idx:], y.iloc[split_idx:]

    params = cfg.get("lightgbm_params", {})
    model = LGBMRegressor(**params)

    with mlflow.start_run(run_name="train_demand_model"):
        model.fit(X_train, y_train)
        preds = model.predict(X_val)
        metrics = _evaluate_regression(y_val, preds)
        # log metrics and params
        mlflow.log_params(params)
        for k, v in metrics.items():
            mlflow.log_metric(k, v)
        mlflow.sklearn.log_model(model, "model")
    return model, metrics


def _evaluate_regression(y_true: pd.Series, y_pred: pd.Series) -> dict:
    """Compute basic regression metrics."""
    import numpy as np

    mae = float(np.mean(np.abs(y_pred - y_true)))
    rmse = float(np.sqrt(np.mean((y_pred - y_true) ** 2)))
    mape = float(100 * np.mean(np.abs((y_pred - y_true) / (y_true + 1e-8))))
    smape = float(100 * np.mean(2 * np.abs(y_pred - y_true) / (np.abs(y_true) + np.abs(y_pred) + 1e-8)))
    return {"MAE": mae, "RMSE": rmse, "MAPE": mape, "SMAPE": smape}


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Train demand forecasting model")
    parser.add_argument("--start-date", required=True)
    parser.add_argument("--end-date", required=True)
    args = parser.parse_args()

    model, metrics = train_demand_model(args.start_date, args.end_date)
    print("Training complete. Metrics:", metrics)