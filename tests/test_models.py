"""
Unit tests for model training and inference.
"""

from models.demand_model_trainer import train_demand_model


def test_train_demand_model():
    # Train on a short synthetic range
    model, metrics = train_demand_model("2025-01-01", "2025-01-07")
    # Ensure metrics are computed and model has predict method
    assert metrics
    assert hasattr(model, "predict")