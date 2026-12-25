"""Monthly monitoring and conditional retraining DAG.

The Airflow worker must have the project checkout and its Python dependencies.
Set PROJECT_ROOT, PRODUCTION_API_URL, PRODUCTION_API_KEY and
RENDER_DEPLOY_HOOK_URL as Airflow variables/environment variables.
"""

import os
import subprocess
import sys
from pathlib import Path

import pendulum
import requests
from dotenv import load_dotenv
from airflow import DAG
from airflow.operators.python import PythonOperator


PROJECT_ROOT = Path(os.getenv("PROJECT_ROOT", "/opt/churn-prediction-mlops"))
load_dotenv(PROJECT_ROOT / ".env")
API_URL = os.getenv("PRODUCTION_API_URL", "").rstrip("/")
API_KEY = os.getenv("PRODUCTION_API_KEY", "")
DEPLOY_HOOK = os.getenv("RENDER_DEPLOY_HOOK_URL")


def require_runtime_config():
    if not API_URL or not API_KEY:
        raise RuntimeError("PRODUCTION_API_URL and PRODUCTION_API_KEY are required")


def check_monitoring(ti):
    require_runtime_config()
    response = requests.post(
        f"{API_URL}/monitoring/check?limit=1000",
        headers={"X-API-Key": API_KEY},
        timeout=120,
    )
    response.raise_for_status()
    result = response.json()
    ti.xcom_push(key="monitoring_result", value=result)
    return result


def retrain_if_required(ti):
    require_runtime_config()
    result = ti.xcom_pull(task_ids="monitoring", key="monitoring_result")
    if not result.get("retrain_required"):
        return {"status": "SKIPPED", "reason": "monitoring thresholds not exceeded"}

    job = result.get("retraining_job") or {}
    job_id = job.get("job_id")
    command = [
        sys.executable,
        str(PROJECT_ROOT / "model_training/retrain_worker.py"),
        "--job-id",
        job_id or "",
        "--status-url",
        API_URL,
        "--api-key",
        API_KEY,
    ]
    subprocess.run(command, cwd=PROJECT_ROOT, check=True)
    return {"status": "SUCCEEDED", "job_id": job_id}


def deploy_if_promoted(ti):
    require_runtime_config()
    result = ti.xcom_pull(task_ids="retraining") or {}
    if result.get("status") != "SUCCEEDED":
        return "SKIPPED"
    if not DEPLOY_HOOK:
        raise RuntimeError("RENDER_DEPLOY_HOOK_URL is required after promotion")
    response = requests.get(DEPLOY_HOOK, timeout=60)
    response.raise_for_status()
    return "DEPLOY_TRIGGERED"


with DAG(
    dag_id="churn_monthly_monitoring_retraining",
    start_date=pendulum.datetime(2026, 1, 1, tz="UTC"),
    schedule="0 0 1 * *",
    catchup=False,
    tags=["mlops", "churn", "monitoring"],
) as dag:
    monitoring = PythonOperator(
        task_id="monitoring",
        python_callable=check_monitoring,
    )
    retraining = PythonOperator(
        task_id="retraining",
        python_callable=retrain_if_required,
    )
    deployment = PythonOperator(
        task_id="deployment",
        python_callable=deploy_if_promoted,
    )

    monitoring >> retraining >> deployment
