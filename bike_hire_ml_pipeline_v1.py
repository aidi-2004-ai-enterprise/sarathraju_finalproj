# cycle_hire_ml_pipeline_v1.py
from __future__ import annotations

from datetime import datetime
from typing import Final

import io
import json

from airflow import DAG
from airflow.operators.python import PythonOperator, get_current_context
from airflow.providers.google.cloud.operators.bigquery import BigQueryInsertJobOperator

# ML & GCP libs for Task 2
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
import joblib
from google.cloud import bigquery, storage


# ----------------- CONFIG (constants) -----------------
PROJECT_ID: Final[str]        = "cloudml-469417"
DATASET_ID: Final[str]        = "MLdemo"              # BigQuery dataset (EU or EU dual-region)
TABLE_ID: Final[str]          = "training_data"       # created/overwritten by Task 1
BQ_LOCATION: Final[str]       = "EU"                  # london_bicycles lives in EU
GCS_BUCKET: Final[str]        = "ml-pipeline-airflow" # GCS bucket (EU/EU dual-region)
ARTIFACTS_PREFIX: Final[str]  = "artifacts/cycle_hire"
# ------------------------------------------------------


# ----------------- DEFAULT DAG ARGS -------------------
default_args: dict[str, object] = {
    "owner": "airflow",
    "retries": 1,
}
# ------------------------------------------------------


# ----------------- TASK 2: train & persist ------------
def train_and_persist() -> str:
    """
    Loads the table written by Task 1 from BigQuery (EU),
    trains a small Linear Regression, saves model + metrics to GCS,
    and returns a JSON metrics summary (pushed to XCom by PythonOperator).
    """
    ctx = get_current_context()
    run_id: str = (ctx.get("run_id") or "manual").replace("/", "_")
    table_fqn: str = f"{PROJECT_ID}.{DATASET_ID}.{TABLE_ID}"

    # --- Read data from BigQuery (EU) ---
    bq_client: bigquery.Client = bigquery.Client(project=PROJECT_ID)
    sql: str = f"SELECT hour, dow, duration_sec FROM `{table_fqn}`"
    df: pd.DataFrame = (
        bq_client.query(sql, location=BQ_LOCATION)
        .result()
        .to_dataframe(create_bqstorage_client=False)
    )
    if df.empty:
        raise RuntimeError("No data found in training_data. Ensure Task 1 succeeded and date range is valid.")

    # --- Prepare features/target ---
    X = df[["hour", "dow"]].values
    y = df["duration_sec"].values

    # --- Train a tiny model & evaluate ---
    model: LinearRegression = LinearRegression()
    model.fit(X, y)
    preds = model.predict(X)
    mse: float = float(mean_squared_error(y, preds))

    # --- Serialize artifacts in-memory ---
    metrics: dict[str, float | int] = {"mean_squared_error": mse, "n_rows": int(len(df))}
    metrics_json: str = json.dumps(metrics)

    buf = io.BytesIO()
    joblib.dump(model, buf)
    buf.seek(0)

    # --- Write artifacts to GCS (EU bucket) ---
    gcs_client: storage.Client = storage.Client(project=PROJECT_ID)
    bucket = gcs_client.bucket(GCS_BUCKET)

    model_path: str = f"{ARTIFACTS_PREFIX}/{run_id}/cycle_model.pkl"
    metrics_path: str = f"{ARTIFACTS_PREFIX}/{run_id}/metrics.json"

    bucket.blob(model_path).upload_from_file(buf, rewind=True)
    bucket.blob(metrics_path).upload_from_string(metrics_json, content_type="application/json")

    return metrics_json
# ------------------------------------------------------


# ----------------- TASK 3: notify ---------------------
def log_completion() -> None:
    """
    Logs a completion message with metrics to task logs (visible in Cloud Logging).
    """
    ctx = get_current_context()
    ti = ctx["ti"]
    metrics_json: str | None = ti.xcom_pull(task_ids="train_model")
    print("🎉 Model training complete! Metrics:", metrics_json)
# ------------------------------------------------------


with DAG(
    dag_id="cycle_hire_ml_pipeline_v1",
    schedule_interval="0 0 * * 0",  # weekly (Sun 00:00 UTC)
    start_date=datetime(2025, 1, 1),
    catchup=False,
    default_args=default_args,
    tags=["ml", "bicycle"],
) as dag:

    # -------- Task 1: Extract (EU-aware) ----------
    extract_sql: str = f"""
    CREATE OR REPLACE TABLE `{PROJECT_ID}.{DATASET_ID}.{TABLE_ID}` AS
    SELECT
      start_date AS ts,
      EXTRACT(HOUR FROM start_date)      AS hour,
      EXTRACT(DAYOFWEEK FROM start_date) AS dow,
      duration AS duration_sec
    FROM `bigquery-public-data.london_bicycles.cycle_hire`
    WHERE start_date BETWEEN '2016-01-01' AND '2016-01-07';
    """

    extract_bq_data: BigQueryInsertJobOperator = BigQueryInsertJobOperator(
        task_id="extract_bq_data",
        configuration={
            "query": {
                "query": extract_sql,
                "useLegacySql": False,
                "priority": "INTERACTIVE",
                "destinationTable": {
                    "projectId": PROJECT_ID,
                    "datasetId": DATASET_ID,
                    "tableId": TABLE_ID,
                },
                "writeDisposition": "WRITE_TRUNCATE",
            }
        },
        location=BQ_LOCATION,  # keep all jobs in EU
    )

    # -------- Task 2: Train & Persist -------------
    train_model: PythonOperator = PythonOperator(
        task_id="train_model",
        python_callable=train_and_persist,
    )

    # -------- Task 3: Notify (log) ----------------
    notify: PythonOperator = PythonOperator(
        task_id="notify",
        python_callable=log_completion,
    )

    # Orchestration
    extract_bq_data >> train_model >> notify
