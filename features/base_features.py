"""
Basic time features used by demand forecasting models.

These functions take a DataFrame with a timestamp column and add
features such as hour of day, day of week, weekend flag, holiday
indicator, etc.  Adjust or extend as needed for your locale.
"""

import pandas as pd


def add_time_features(df: pd.DataFrame, time_col: str = "time_bucket") -> pd.DataFrame:
    """
    Add simple temporal features (hour, day of week, weekend, month).

    Args:
        df: input DataFrame
        time_col: name of the datetime column

    Returns:
        DataFrame with new columns added
    """
    ts = pd.to_datetime(df[time_col])
    df = df.copy()
    df["hour"] = ts.dt.hour
    df["day_of_week"] = ts.dt.dayofweek  # Monday=0, Sunday=6
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)
    df["month"] = ts.dt.month
    df["day"] = ts.dt.day
    return df