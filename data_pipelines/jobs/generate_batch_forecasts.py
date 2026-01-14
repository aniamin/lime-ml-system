"""
Job to generate batch demand forecasts over a horizon and store
results for use in rebalancing and dashboards.

This script loads the production model from the model registry,
builds feature rows for a future time grid, predicts demand, and
writes the forecasts to a destination table or file.  It can be
scheduled via Airflow or run on demand.
"""

from datetime import datetime, timedelta
from typing import Optional, List

import pandas as pd

from features.demand_features import build_demand_features
from models.model_registry import load_production_model


def generate_batch_forecasts(horizon_hours: int = 24, dest_path: Optional[str] = None) -> pd.DataFrame:
    """
    Generate forecasts for all city/zone combinations over the given horizon.

    Args:
        horizon_hours: forecast horizon in hours
        dest_path: optional path to write predictions

    Returns:
        DataFrame containing features and predictions
    """
    model = load_production_model()

    now = datetime.utcnow()
    time_buckets: List[datetime] = [now + timedelta(minutes=15) * i for i in range(horizon_hours * 4)]

    # For demonstration we build features for a single dummy city/zone.  In
    # production you would generate a grid of all city/zone pairs.
    df_features = build_demand_features(start_date=now.strftime("%Y-%m-%d"), end_date=(now + timedelta(days=1)).strftime("%Y-%m-%d"), for_training=False)
    # You would normally adjust the above function to accept explicit timestamps rather than a date range.

    if hasattr(model, "feature_names_in_"):
        X = df_features[model.feature_names_in_]
    else:
        X = df_features.drop(columns=["city_id", "zone_id", "time_bucket"], errors="ignore")

    preds = model.predict(X)
    df_features["y_pred"] = preds

    if dest_path:
        df_features.to_parquet(dest_path, index=False)

    return df_features


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Generate batch demand forecasts")
    parser.add_argument("--horizon", type=int, default=24)
    parser.add_argument("--dest")
    args = parser.parse_args()

    df = generate_batch_forecasts(args.horizon, args.dest)
    print(f"Generated {len(df)} forecast rows")