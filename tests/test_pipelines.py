"""
Tests for data pipeline jobs.
"""

from data_pipelines.jobs.build_training_dataset import build_training_dataset


def test_build_training_dataset():
    df = build_training_dataset("2025-01-01", "2025-01-03")
    assert not df.empty
    # Check that necessary columns exist
    assert "y" in df.columns