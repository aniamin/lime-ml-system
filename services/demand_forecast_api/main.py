"""
FastAPI application for real‑time demand forecasting.

Exposes a `/forecast` endpoint that accepts a city, zone and list
of timestamps and returns predicted demand values from the
production model.  To run locally:

```bash
uvicorn services.demand_forecast_api.main:app --reload --port 8000
```
"""

from datetime import datetime
from typing import List

from fastapi import FastAPI
from pydantic import BaseModel

from features.feature_store import FeatureStore
from models.demand_model_inference import predict_demand

app = FastAPI(title="Lime Demand Forecast API")
feature_store = FeatureStore()


class ForecastRequest(BaseModel):
    city_id: str
    zone_id: str
    timestamps: List[datetime]


class ForecastResponse(BaseModel):
    predictions: List[float]


@app.post("/forecast", response_model=ForecastResponse)
def forecast(req: ForecastRequest) -> ForecastResponse:
    df_features = feature_store.get_demand_features(
        city_id=req.city_id,
        zone_id=req.zone_id,
        timestamps=req.timestamps,
    )
    preds = predict_demand(df_features)
    return ForecastResponse(predictions=list(map(float, preds)))