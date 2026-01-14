"""
Airflow DAG to refresh training data for the demand model.

This DAG runs daily (or as configured) and calls the
`build_training_dataset` job over the previous day to append
fresh data to the training table.  Adjust start_date and
schedule_interval as needed.
"""

from datetime import datetime, timedelta
from airflow import DAG
from airflow.operators.python import PythonOperator

from data_pipelines.jobs.build_training_dataset import build_training_dataset

default_args = {
    "owner": "ml-team",
    "depends_on_past": False,
    "retries": 1,
    "retry_delay": timedelta(minutes=10),
}

with DAG(
    "demand_training_data",
    default_args=default_args,
    description="Builds ML-ready training datasets for demand forecasting",
    schedule_interval="@daily",
    start_date=datetime(2025, 1, 1),
    catchup=False,
) as dag:

    def build(**context):
        # We take the execution date from Airflow and build training data for that day.
        execution_date = context["ds"]  # YYYY-MM-DD string
        build_training_dataset(execution_date, execution_date)

    task_build = PythonOperator(
        task_id="build_training_dataset",
        python_callable=build,
        provide_context=True,
    )