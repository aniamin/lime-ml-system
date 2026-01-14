"""
Inference utilities for the demand forecasting model.

Provides functions to load the production model and perform
predictions on new feature data.  This module is used by both
batch jobs and the online inference service.
"""

from typing import Iterable
import pandas as pd
import mlflow

from models.model_registry import load_production_model


def predict_demand(features: pd.DataFrame) -> pd.Series:
    """
    Predict demand using the production model.

    Args:
        features: DataFrame of input features (without target)

    Returns:
        Pandas Series of predictions
    """
    model = load_production_model()
    if hasattr(model, "feature_names_in_"):
        X = features[model.feature_names_in_]
    else:
        X = features
    preds = model.predict(X)
    return pd.Series(preds, index=features.index)