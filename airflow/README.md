# Airflow orchestration

The DAG in `dags/churn_ml_pipeline.py` runs at 00:00 UTC on the first day of
each month:

```text
POST /monitoring/check
    -> build a versioned dataset from labeled production data
    -> run retrain_worker.py only when retrain_required=true
    -> evaluate candidate against Champion
    -> promote candidate when the quality gate passes
    -> push promoted model to the deploy branch
    -> GitHub Actions runs CI and calls the Render deploy hook
```

Put these values in the project `.env` file. The DAG loads that file automatically:

```text
PROJECT_ROOT=/opt/churn-prediction-mlops
PRODUCTION_API_URL=https://<backend>.onrender.com
PRODUCTION_API_KEY=<backend API key>
RENDER_DEPLOY_HOOK_URL=<Render deploy hook, used by GitHub Actions>
AUTO_PUSH_MODEL=true
GIT_REMOTE=origin
DEPLOY_BRANCH=deploy
DATASET_ROOT=/opt/churn-prediction-mlops/datasets/churn
```

For local simulation, run the monitoring rule tests and the scenario generator;
do not wait for the monthly schedule.

The retraining worker now creates a dataset snapshot from raw_inputs joined
with labeled predictions before starting training. It passes the resulting
dataset path and dataset ID to the trainer, which records both values as MLflow
tags. A run cannot start when the labeled data is missing, invalid, too small,
or contains only one class.

For Registry-backed serving, set MODEL_SOURCE=mlflow. The API then loads the
champion alias from MLflow. To roll back, run:
python model_training/rollback_registry.py --version VERSION

The production retraining path intentionally stops when there are no labeled
predictions. For the first bootstrap run only, use:
python model_training/retrain_worker.py --dataset-path train.csv
--dataset-id bootstrap-local --test test.csv
