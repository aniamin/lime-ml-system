"""
Simple feature store interface.

This class abstracts away the process of fetching precomputed
features for inference.  In a real deployment this would
integrate with a production feature store such as Feast.
"""

from typing import List, Dict, Any
from datetime import datetime

import pandas as pd

from features.demand_features import build_demand_features


class FeatureStore:
    """A minimal feature store wrapper for demand forecasting."""

    def __init__(self, backend: str = "local") -> None:
        self.backend = backend

    def get_demand_features(self, city_id: str, zone_id: str, timestamps: List[datetime]) -> pd.DataFrame:
        """
        Fetch feature rows for a set of timestamps.

        Args:
            city_id: city identifier
            zone_id: zone identifier
            timestamps: list of timestamps to predict

        Returns:
            DataFrame of features
        """
        # For demonstration we ignore the city/zone filter and generate
        # features for the full date range covering the timestamps.
        if not timestamps:
            return pd.DataFrame()
        start_date = min(timestamps).strftime("%Y-%m-%d")
        end_date = (max(timestamps) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
        df = build_demand_features(start_date, end_date, for_training=False)
        # Filter by timestamps; in practice would index by city/zone/time
        return df[df["time_bucket"].isin(timestamps)]

    def get_training_dataset(self, start_date: str, end_date: str) -> pd.DataFrame:
        """
        Convenience wrapper around build_demand_features with for_training=True.
        """
        return build_demand_features(start_date, end_date, for_training=True)