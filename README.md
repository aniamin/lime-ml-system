# Lime Demand Forecasting & Vehicle Positioning ML System

This repository contains a full-stack machine‑learning system for Lime's demand forecasting and vehicle positioning.  It includes end‑to‑end pipelines for ingesting data, constructing features, training and deploying models, generating forecasts, and creating rebalancing plans for Lime’s fleet.  The goal is to forecast scooter and bike demand per `city × zone × time` and optimize the redistribution of vehicles to maximize service availability.

## Repository Layout

```
.
├── README.md
├── notebooks/
│   ├── 01_eda_demand_forecasting.ipynb
│   ├── 02_feature_engineering_demand.ipynb
│   ├── 03_model_training_demand.ipynb
│   ├── 04_model_evaluation_and_backtest.ipynb
│   ├── 05_rebalancing_simulation_and_eval.ipynb
│   └── 06_error_analysis_city_zone.ipynb
├── data_pipelines/
│   ├── dags/
│   │   ├── demand_forecasting_etl_dag.py
│   │   └── demand_training_data_dag.py
│   └── jobs/
│       ├── build_training_dataset.py
│       ├── generate_batch_forecasts.py
│       └── generate_rebalancing_tasks.py
├── features/
│   ├── __init__.py
│   ├── base_features.py
│   ├── demand_features.py
│   ├── weather_features.py
│   ├── event_features.py
│   └── feature_store.py
├── models/
│   ├── __init__.py
│   ├── demand_model_trainer.py
│   ├── demand_model_inference.py
│   ├── model_registry.py
│   └── optimization/
│       ├── __init__.py
│       ├── rebalancing_heuristics.py
│       └── routing_interface.py
├── services/
│   ├── demand_forecast_api/
│   │   ├── __init__.py
│   │   ├── main.py
│   │   └── requirements.txt
│   └── rebalancing_service/
│       ├── __init__.py
│       ├── main.py
│       └── requirements.txt
├── monitoring/
│   ├── metrics_calculation.py
│   ├── drift_detection.py
│   ├── model_performance_dashboard_spec.yml
│   └── alerting_rules.yml
├── tests/
│   ├── __init__.py
│   ├── test_features.py
│   ├── test_models.py
│   ├── test_pipelines.py
│   └── test_services.py
├── config/
│   ├── data_sources.yml
│   ├── training_config.yml
│   ├── forecast_config.yml
│   └── optimization_config.yml
├── requirements.txt
└── Makefile
```

### Notebooks

The `notebooks/` folder contains Jupyter notebooks for exploratory data analysis (EDA), feature engineering, model training, backtesting, rebalancing simulation, and error analysis.  These notebooks are meant for interactive research and are not used directly in production.  Insights gained here should be translated into reusable code in the `features/` and `models/` packages.

### Data Pipelines

Under `data_pipelines/` you will find Airflow DAGs and batch jobs responsible for extracting, transforming and loading data.  The DAGs orchestrate the flow of data from raw ingestion layers through intermediate aggregates to the ML‑ready feature tables used for model training and inference.  The jobs implement the actual logic for constructing these tables and generating forecast outputs.

### Feature Engineering

Feature definitions live in the `features/` package.  These modules encapsulate the construction of time‑based features (lags, rolling statistics), environmental features (weather, events) and any domain‑specific enrichments required by the models.  A simple feature store wrapper is provided to serve features to inference services.

### Models

The `models/` package provides scripts for training and inference.  `demand_model_trainer.py` trains a LightGBM model on historical data and logs metrics and artifacts via MLflow.  `demand_model_inference.py` loads the production model from the registry and exposes a thin wrapper for batch and real‑time prediction.  `optimization/` contains heuristics for rebalancing vehicles based on demand forecasts.

### Services

Two microservices are included:

* **Demand Forecast API** – A FastAPI server that takes a city, zone and timestamp and returns a forecast.  This service uses the feature store and the production model to generate real‑time demand predictions.
* **Rebalancing Service** – A service that reads current forecasts and vehicle states and outputs suggested rebalancing plans for operations teams.  The service uses heuristics from the `optimization/` package and can be extended with more sophisticated solvers.

### Monitoring

Monitoring scripts track forecast accuracy, data drift and business KPIs.  Metrics are computed and stored daily.  Dashboard and alerting specifications are provided as YAML files that can be used with Grafana or Prometheus.

### Tests

Unit tests ensure that features, models, pipelines and services behave as expected.  Use `pytest` to run the test suite.

### Configuration

All configuration (data sources, model training parameters, forecast schedules, optimization settings) is stored in `config/` so that code remains flexible and environment agnostic.

### Development

Install dependencies with `pip install -r requirements.txt`.  Then run `pytest` to execute the tests.  Notebooks require JupyterLab or classic Jupyter.  Use the provided Makefile to build Docker images or run common tasks.

## Getting Started

1. Update the `config/` files to point to your data sources and desired training dates.
2. Run the Airflow DAGs in `data_pipelines/dags/` to generate ML‑ready data.
3. Use the notebooks under `notebooks/` to explore the data and validate feature engineering ideas.
4. Train the model by running `python -m models.demand_model_trainer --start-date YYYY-MM-DD --end-date YYYY-MM-DD`.
5. Register the model in your MLflow registry and deploy the forecast service.
6. Use the rebalancing service to convert forecasts into actionable tasks.

## License

This project is proprietary and intended for internal use by Lime.  Redistribution outside of Lime is prohibited.