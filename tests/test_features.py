"""
Unit tests for feature engineering.

These tests check that basic feature functions run without errors and
produce the expected shapes and columns.
"""

from features.demand_features import build_demand_features


def test_build_demand_features_runs():
    df = build_demand_features("2025-01-01", "2025-01-02", for_training=True)
    assert not df.empty
    # Ensure target column is present
    assert "y" in df.columns
    # Ensure at least one lagged feature exists
    assert any(col.startswith("y_lag_") for col in df.columns)