"""
Event feature joiner.

This module joins events such as holidays or city events to the
demand dataset.  In production, events would come from an API or
database of events by city and time.  Here we add a simple binary
flag and a random intensity score.
"""

import pandas as pd
import numpy as np


def join_events(df: pd.DataFrame) -> pd.DataFrame:
    """
    Join synthetic event features to the demand dataset.

    Adds a binary flag `is_event` and a continuous event intensity.

    Args:
        df: DataFrame with a time_bucket column

    Returns:
        DataFrame with event columns added
    """
    n = len(df)
    df = df.copy()
    # Random events: 5% chance of an event; intensity between 0 and 1
    df["is_event"] = (np.random.rand(n) < 0.05).astype(int)
    df["event_intensity"] = df["is_event"] * np.random.rand(n)
    return df