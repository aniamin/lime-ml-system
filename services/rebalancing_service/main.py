"""
Service for generating rebalancing plans.

This FastAPI service reads current forecasts and vehicle states,
applies the rebalancing heuristics and returns a list of tasks.
For demonstration we accept file paths rather than querying a
database.  Replace with your data sources as needed.
"""

from typing import List
from datetime import datetime

from fastapi import FastAPI, UploadFile, File
import pandas as pd

from models.optimization.rebalancing_heuristics import generate_rebalancing_plan

app = FastAPI(title="Lime Rebalancing Service")


@app.post("/rebalancing_plan")
async def rebalancing_plan(forecasts: UploadFile = File(...), vehicles: UploadFile = File(...)) -> List[dict]:
    """
    Create a rebalancing plan given forecasts and vehicle states.

    Upload two Parquet files: forecasts and vehicle states.  The
    service returns a list of task dictionaries.
    """
    df_forecasts = pd.read_parquet(forecasts.file)
    df_vehicles = pd.read_parquet(vehicles.file)
    tasks_df = generate_rebalancing_plan(df_forecasts, df_vehicles)
    return tasks_df.to_dict(orient="records")