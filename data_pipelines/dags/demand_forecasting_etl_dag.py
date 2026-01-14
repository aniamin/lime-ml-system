"""
Airflow DAG for end‑to‑end ETL of demand forecasting data.

This DAG runs daily and orchestrates the movement of raw data through
bronze, silver and gold layers.  It triggers intermediate jobs such
as building zone‑time aggregations and computing training datasets.

Note: This file serves as a sample.  Adjust schedule intervals,
dependencies and operator details to suit your production environment.
"""

from datetime import datetime, timedelta
from airflow import DAG
from airflow.operators.python import PythonOperator

# Replace with your real job functions
def ingest_raw_data(**context):
    """Placeholder for raw data ingestion logic."""
    print("Ingesting raw data...")

def build_silver_tables(**context):
    """Placeholder for silver layer table construction."""
    print("Building silver tables...")

def build_gold_features(**context):
    """Placeholder for gold layer feature construction."""
    print("Building gold features...")

default_args = {
    "owner": "ml-team",
    "depends_on_past": False,
    "retries": 1,
    "retry_delay": timedelta(minutes=5),
}

with DAG(
    "demand_forecasting_etl",
    default_args=default_args,
    description="ETL pipeline for demand forecasting data",
    schedule_interval="@daily",
    start_date=datetime(2025, 1, 1),
    catchup=False,
) as dag:

    task_ingest = PythonOperator(
        task_id="ingest_raw_data",
        python_callable=ingest_raw_data,
        provide_context=True,
    )

    task_silver = PythonOperator(
        task_id="build_silver_tables",
        python_callable=build_silver_tables,
        provide_context=True,
    )

    task_gold = PythonOperator(
        task_id="build_gold_features",
        python_callable=build_gold_features,
        provide_context=True,
    )

    task_ingest >> task_silver >> task_gold