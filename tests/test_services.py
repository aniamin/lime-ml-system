"""
Basic tests for service helpers.

Here we verify that the prediction utility returns a result
of appropriate length and type when given a small feature set.
"""

import pandas as pd
from features.demand_features import build_demand_features
from models.demand_model_trainer import train_demand_model
from models.demand_model_inference import predict_demand


def test_predict_demand():
    # Train a model on minimal data to register as production; use direct load
    model, _ = train_demand_model("2025-01-01", "2025-01-03")
    df = build_demand_features("2025-01-03", "2025-01-04", for_training=False)
    preds = predict_demand(df)
    assert len(preds) == len(df)