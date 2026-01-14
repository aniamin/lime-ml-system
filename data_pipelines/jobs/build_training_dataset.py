"""
Job to build ML‑ready training dataset for demand forecasting.

This script fetches raw and intermediate data from the data warehouse,
constructs features via the `features` package and writes the result
to a destination (e.g. Parquet, database).  It can be called from
Airflow or run standalone for ad‑hoc builds.
"""

from typing import Optional
from datetime import datetime

import pandas as pd

# Example of using SQLAlchemy or Spark; replace with your engine
try:
    from sqlalchemy import create_engine
except ImportError:
    create_engine = None  # placeholder

from features.demand_features import build_demand_features


def build_training_dataset(start_date: str, end_date: str, dest_path: Optional[str] = None) -> pd.DataFrame:
    """
    Build demand training dataset for the given date range.

    Args:
        start_date: ISO date string (inclusive)
        end_date: ISO date string (exclusive)
        dest_path: optional path or table to write the result

    Returns:
        DataFrame with target y and feature columns
    """
    df = build_demand_features(start_date, end_date, for_training=True)
    df = df.dropna(subset=["y"])  # remove rows without target

    if dest_path:
        # Write as Parquet; replace with DB writes as needed
        df.to_parquet(dest_path, index=False)

    return df


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Build training dataset")
    parser.add_argument("--start-date", required=True)
    parser.add_argument("--end-date", required=True)
    parser.add_argument("--dest", required=False)
    args = parser.parse_args()

    df = build_training_dataset(args.start_date, args.end_date, args.dest)
    print(f"Built dataset with {len(df)} rows")