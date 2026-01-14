"""
Weather feature joiner.

This module provides a function to join weather data to the main
DataFrame.  In a production system it would query or fetch
weather observations for each city/zone/time and merge them.  Here
we simulate simple features.
"""

import pandas as pd
import numpy as np


def join_weather(df: pd.DataFrame) -> pd.DataFrame:
    """
    Join synthetic weather features to the demand dataset.

    Adds temperature, rainfall and a binary bad weather indicator.

    Args:
        df: demand DataFrame with a time_bucket column

    Returns:
        DataFrame with weather columns added
    """
    n = len(df)
    df = df.copy()
    # Random weather features: temperature (°C), rainfall (mm), wind (m/s)
    df["temp"] = np.random.normal(loc=20, scale=10, size=n)
    df["rainfall"] = np.random.exponential(scale=2, size=n)
    df["wind"] = np.random.normal(loc=3, scale=1, size=n)
    df["bad_weather"] = ((df["rainfall"] > 5) | (df["temp"] < 5)).astype(int)
    return df