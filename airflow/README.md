# Airflow orchestration

The DAG in `dags/churn_ml_pipeline.py` runs at 00:00 UTC on the first day of
each month:

```text
POST /monitoring/check
    -> run retrain_worker.py only when retrain_required=true
    -> evaluate candidate against Champion
    -> promote candidate when the quality gate passes
    -> call Render deploy hook
```

Put these values in the project `.env` file. The DAG loads that file automatically:

```text
PROJECT_ROOT=/opt/churn-prediction-mlops
PRODUCTION_API_URL=https://<backend>.onrender.com
PRODUCTION_API_KEY=<backend API key>
RENDER_DEPLOY_HOOK_URL=<Render deploy hook>
```

For local simulation, run the monitoring rule tests and the scenario generator;
do not wait for the monthly schedule.
