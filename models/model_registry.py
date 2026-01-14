"""
Model registry helpers using MLflow.

This module centralizes logic for registering and loading production
models.  Use these functions in training and inference scripts to
ensure a consistent model name and version management.
"""

import mlflow

MODEL_NAME = "lime_demand_forecast"


def register_model(run_id: str, stage: str = "Staging") -> None:
    """
    Register a model from a run in MLflow.

    Args:
        run_id: MLflow run ID containing a logged model artifact
        stage: model stage to transition to (e.g. "Staging" or "Production")
    """
    model_uri = f"runs:/{run_id}/model"
    mlflow.register_model(model_uri, MODEL_NAME)
    client = mlflow.tracking.MlflowClient()
    latest_version = client.get_latest_versions(MODEL_NAME, stages=[stage])[0].version
    client.transition_model_version_stage(
        name=MODEL_NAME,
        version=latest_version,
        stage=stage,
    )


def load_production_model():
    """
    Load the latest production version of the demand forecasting model.

    Returns:
        MLflow pyfunc model ready for prediction
    """
    model_uri = f"models:/{MODEL_NAME}/Production"
    return mlflow.pyfunc.load_model(model_uri)