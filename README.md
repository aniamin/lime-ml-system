# Lime Demand Forecasting and Vehicle Repositioning ML System

This repository contains a complete end-to-end machine learning platform designed to:
1. Forecast demand at the `(city, zone, time bucket)` level
2. Generate vehicle rebalancing plans so that Lime provides vehicles where and when riders need them

It includes:
- Data ingestion and ETL pipelines
- Feature engineering and standardized feature store
- Model training and evaluation workflow
- Batch and real-time inference systems
- Rebalancing logic to convert forecasts into operational actions
- Monitoring, drift detection and continuous retraining

---

## Repository Structure
```

.
├── notebooks/
├── data_pipelines/
│   ├── dags/
│   └── jobs/
├── features/
├── models/
│   └── optimization/
├── services/
│   ├── demand_forecast_api/
│   └── rebalancing_service/
├── monitoring/
├── config/
├── tests/
├── requirements.txt
└── README.md
```
---

## End-to-End System Overview

1. Raw data (trips, telemetry, weather, events) is ingested
2. Data pipelines aggregate demand per zone and time bucket
3. ML-ready Gold datasets are produced
4. Models are trained and evaluated
5. Best performing models are deployed
6. Batch forecasts and real-time APIs serve predictions
7. Rebalancing logic converts predictions into vehicle movements
8. Monitoring ensures accuracy, detects drift and triggers retraining

---

# 1. Problem Definition and Target

### Goal
Predict the number of expected scooter rides in the next time period for every `(city, zone, time_bucket)`.

### Target Variable
`y = number of completed rides per zone per 15-minute bucket`.

### Data Sources
Configured in `config/data_sources.yml`:
- Trip events
- GPS/telemetry and battery status
- Weather (temperature, rain/snow)
- Public events
- Calendar/holidays
- Static zone attributes

---

# 2. Data Pipelines (Bronze → Silver → Gold)

Data pipelines live in `data_pipelines/`.

### Bronze Layer (Raw)
- `*_raw` tables or files
- Stored exactly as ingested

### Silver Layer (Cleaned & Aggregated)
- Trips cleaned and assigned to zones
- Aggregates per zone/time:
  - `zone_time_demand` (ride count)
  - `zone_time_supply` (vehicles, avg battery)
  - `zone_time_weather`
  - `zone_time_events`

### Gold Layer (ML Ready)
A single joined dataset with:
- Target `y`
- Temporal features
- Lagged and rolling demand windows
- Supply metrics
- Weather & event indicators

Generated via:
python data_pipelines/jobs/build_training_dataset.py

yaml
Copy code

Batch DAGs run daily:
- `demand_forecasting_etl_dag.py`
- `demand_training_data_dag.py`

---

# 3. Feature Engineering

All feature logic is in `features/`.

### Temporal Features (`base_features.py`)
- hour
- day of week
- weekend flag
- holiday flag (extensible)

### Demand History Features (`demand_features.py`)
- `y_lag_1`, `y_lag_2`, `y_lag_4`, `y_lag_8`
- `y_rolling_1h`
- `y_same_hour_last_week`

### Supply Features
- available vehicles
- average battery level
- low-battery ratio

### Weather Features (`weather_features.py`)
- temperature
- precipitation
- bad weather indicator

### Event Features (`event_features.py`)
- event presence
- intensity score

### Feature Store (`feature_store.py`)
Same feature logic used for:
- training
- batch inference
- real-time inference

This prevents training-serving mismatch.

---

# 4. Model Selection and Rationale

Models evaluated:

## 4.1 Baselines
- **Naïve persistence**: `y_hat = y_{t-1}`
- **Weekly persistence**: `y_hat = y_{t-7days}`

Used to verify that ML is truly improving accuracy.

## 4.2 Primary Model: LightGBM (Gradient Boosting Decision Trees)
Chosen because it:
- Works extremely well on tabular structured data
- Captures non-linear relationships
- Handles missing values
- Trains quickly and efficiently
- Provides feature importance for interpretability
- Is easy to deploy and scale

This is the default production model.

## 4.3 Optional Models Tested
- LSTM
- Temporal Fusion Transformer (TFT)

Used when patterns are highly temporal or multi-horizon.

---

# 5. Training, Backtesting and Model Optimisation

### Training a Model
```
python -m models.demand_model_trainer
--start-date YYYY-MM-DD
--end-date YYYY-MM-DD
```

The trainer:
- Loads Gold dataset
- Splits by time (train vs validation)
- Fits LightGBM
- Logs metrics + model to MLflow registry

### Model Evaluation
Metrics used:
- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)
- Mean Absolute Percentage Error (MAPE)
- Symmetric MAPE (SMAPE)

Backtesting notebook:
```
notebooks/04_model_evaluation_and_backtest.ipynb
```
### Optimisation Methods

#### 1. Hyperparameters
Tune LightGBM:
- learning_rate
- num_leaves
- max_depth
- n_estimators
- regularisation parameters

Tools:
- Optuna
- Time-series CV

#### 2. Feature Improvements
- New lag/rolling windows
- Fourier features for periodicity
- Spatial neighbouring-zone features
- Zone embeddings
- Future weather forecasts

#### 3. Model Ensembles
Blend:
- LightGBM
- LSTM / TFT

#### 4. Retraining Strategy
- Automated periodic retraining
- Rolling window (last 60–90 days)
- Triggered on drift events

---

# 6. Deployment Architecture

## 6.1 Model Registry
`model_registry.py` uses MLflow:
1. Log run
2. Register new model
3. Promote to `Production`
4. Inference services auto-load latest version

## 6.2 Batch Forecasting Service
```
data_pipelines/jobs/generate_batch_forecasts.py
```

- Loads production model
- Builds feature grid for future timestamps
- Writes predictions to `zone_time_forecasts`

In Airflow, runs hourly or every 30 minutes.

## 6.3 Real-Time Prediction API
`services/demand_forecast_api/main.py` exposes:
POST /forecast

css
```
Input:
city_id, zone_id, timestamps[]
```
```
Output:
demand predictions[]
```

Deploy using Docker + Kubernetes, e.g.:
```
docker build -t lime-demand-api .
```

## 6.4 Rebalancing / Vehicle Routing
`services/rebalancing_service/main.py`:
- Reads predictions + vehicle states
- Identifies surplus/shortage zones
- Outputs reposition actions
- Can later integrate with OR-Tools VRP solver

---

# 7. Monitoring, Drift Detection and Retraining

## 7.1 Forecast Accuracy Monitoring
`monitoring/metrics_calculation.py`:
- Join forecasts vs actuals daily
- Compute MAE/RMSE/MAPE/SMAPE
- Store metrics per:
  - city
  - zone type
  - hour-of-day
  - weather condition

Dashboard spec:
`monitoring/model_performance_dashboard_spec.yml`

## 7.2 Data Quality and Drift Monitoring
`monitoring/drift_detection.py`:
- Compare recent vs training period feature distributions
- PSI or KS statistics detect:
  - seasonal shift
  - operational policy changes
  - major city events

Retrain if thresholds exceeded.

## 7.3 Business KPIs
Measure impact:
- % demand served
- average walk distance
- utilisation per vehicle
- rebalancing cost

These guide whether a model is deployed, rolled back, or retrained.

## 7.4 Alerts
`monitoring/alerting_rules.yml` defines rules:
- accuracy degradation
- extreme drift
- business KPI threshold breaches

Targets:
- Slack
- Teams
- PagerDuty

## 7.5 Continuous Retraining Loop
Triggered by:
- Drift detection
- Accuracy below threshold
- New fleet patterns
- Seasonal transitions

Validated via:
- holdout window
- A/B city experiment
- canary rollout

---

# 8. Getting Started

1. Install dependencies
pip install -r requirements.txt

kotlin
Copy code

2. Configure data sources
Edit:
config/data_sources.yml

kotlin
Copy code

3. Build training data
python data_pipelines/jobs/build_training_dataset.py

markdown
Copy code

4. Train the model
```
python -m models.demand_model_trainer
```

5. View notebooks for EDA and validation

6. Deploy batch forecasting + API services

7. Start monitoring + retraining loop

---

# Summary

This repository provides a complete platform for:
- Understanding demand patterns
- Forecasting demand accurately
- Deploying models to production
- Generating vehicle rebalancing plans
- Monitoring models over time
- Continuously improving accuracy and business impact

It is structured for simplicity, modularity and operational reliability.
