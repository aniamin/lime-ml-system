"""
Feature engineering for demand forecasting.

This module joins the base demand and supply tables and constructs
lagged and aggregated features.  It also joins exogenous signals
such as weather and events via other feature modules.

The functions here should avoid data leakage by ensuring that
only historical information up to the prediction timestamp is used.
"""

from datetime import datetime, timedelta
from typing import Optional

import pandas as pd
import numpy as np

from features.base_features import add_time_features
from features.weather_features import join_weather
from features.event_features import join_events


def get_zone_time_base(start_date: str, end_date: str, freq: str = "15min") -> pd.DataFrame:
    """
    Stubbed function to construct base demand and supply tables.

    In a production environment this function would query a
    warehouse for `zone_time_demand` and `zone_time_supply` tables
    and merge them on city_id, zone_id and time_bucket.  Here
    we return a synthetic sample for demonstration.

    Args:
        start_date: inclusive start date string (YYYY-MM-DD)
        end_date: exclusive end date string (YYYY-MM-DD)
        freq: frequency of the time buckets (default 15 minutes)

    Returns:
        DataFrame with columns [city_id, zone_id, time_bucket, y, available_vehicles, avg_battery]
    """
    # Synthetic data: one city, two zones, random demand
    start_ts = datetime.fromisoformat(start_date)
    end_ts = datetime.fromisoformat(end_date)
    time_index = pd.date_range(start=start_ts, end=end_ts, freq=freq, closed="left")
    records = []
    for city_id in ["A"]:
        for zone_id in ["zone_1", "zone_2"]:
            for ts in time_index:
                rides = np.random.poisson(lam=5)
                available_vehicles = np.random.randint(0, 10)
                avg_battery = np.random.uniform(0.2, 1.0)
                records.append((city_id, zone_id, ts, rides, available_vehicles, avg_battery))
    df = pd.DataFrame(records, columns=["city_id", "zone_id", "time_bucket", "y", "available_vehicles", "avg_battery"])
    return df


def add_lagged_demand_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add lagged demand and rolling statistics features.

    Args:
        df: DataFrame with columns city_id, zone_id, time_bucket and y

    Returns:
        DataFrame with additional lag and rolling columns
    """
    df = df.sort_values(["city_id", "zone_id", "time_bucket"])
    for lag in [1, 2, 3, 4, 8]:
        df[f"y_lag_{lag}"] = (
            df.groupby(["city_id", "zone_id"])["y"].shift(lag)
        )

    # rolling mean over last hour (4 buckets for 15‑min frequency)
    df["y_rolling_1h"] = (
        df.groupby(["city_id", "zone_id"])["y"]
        .rolling(window=4, min_periods=1)
        .mean()
        .reset_index(level=[0, 1], drop=True)
    )

    # same hour last week: shift by 4 * 24 * 7 buckets
    df["y_same_hour_last_week"] = (
        df.groupby(["city_id", "zone_id"])["y"].shift(4 * 24 * 7)
    )

    return df


def build_demand_features(start_date: str, end_date: str, for_training: bool = True) -> pd.DataFrame:
    """
    Construct demand features for a date range.

    This function orchestrates joining the base tables, adding time
    features, lagged statistics, and exogenous signals such as
    weather and events.

    Args:
        start_date: inclusive start date
        end_date: exclusive end date
        for_training: whether to include the target column `y`

    Returns:
        DataFrame with features (and target if for_training=True)
    """
    df = get_zone_time_base(start_date, end_date)
    df = add_time_features(df, time_col="time_bucket")
    df = add_lagged_demand_features(df)
    df = join_weather(df)
    df = join_events(df)

    if not for_training:
        df = df.drop(columns=["y"], errors="ignore")
    return df