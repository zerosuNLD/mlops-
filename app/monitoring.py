# Import Libraries
import json
import uuid

import pandas as pd
from sklearn.metrics import roc_auc_score

# Import Custom Modules
from app.db import execute_query
from app.monitoring_rules import decide_retraining
from app.psi import calculate_psi

def get_recent_inputs(limit = 100):
    rows = execute_query(
        """
            SELECT
                GENDER, SENIOR_CITIZEN, PARTNER, DEPENDENTS, TENURE,
                PHONE_SERVICE, MULTIPLE_LINES, INTERNET_SERVICE,
                ONLINE_SECURITY, ONLINE_BACKUP, DEVICE_PROTECTION,
                TECH_SUPPORT, STREAMING_TV, STREAMING_MOVIES, CONTRACT,
                PAPERLESS_BILLING, PAYMENT_METHOD, MONTHLY_CHARGES, TOTAL_CHARGES
            FROM raw_inputs
            ORDER BY timestamp DESC
            LIMIT %s;
        """,
        (limit, )
    )
    columns = [
        'Gender', 'SeniorCitizen', 'Partner', 'Dependents', 'Tenure',
        'PhoneService', 'MultipleLines', 'InternetService', 'OnlineSecurity',
        'OnlineBackup', 'DeviceProtection', 'TechSupport', 'StreamingTV',
        'StreamingMovies', 'Contract', 'PaperlessBilling', 'PaymentMethod',
        'MonthlyCharges', 'TotalCharges'
    ]
    return pd.DataFrame(rows, columns = columns)


def evaluate_retraining(limit = 100):
    """Evaluate available monitoring signals and return an auditable decision.

    Performance metrics are intentionally left as ``None`` until actual labels
    are added to predictions. This prevents an unlabeled prediction from being
    treated as ground truth.
    """
    from app.drift import get_drift_report

    current_inputs = get_recent_inputs(limit = limit)
    _, drift = get_drift_report(limit = limit)
    performance = get_performance_metrics(limit = limit)
    reference = pd.read_csv("data/reference.csv")
    psi_values = [
        calculate_psi(reference[column], current_inputs[column])
        for column in reference.columns
        if column in current_inputs.columns
    ]
    psi_values = [value for value in psi_values if value is not None]
    psi = max(psi_values, default=None)
    previous_rows = execute_query(
        "SELECT PSI FROM monitoring_runs WHERE PSI IS NOT NULL ORDER BY CHECKED_AT DESC LIMIT 1;"
    )
    previous_psi = previous_rows[0][0] if previous_rows else None
    rule_result = decide_retraining(
        drift_share = drift.get("drift_share"),
        psi = psi,
        previous_psi = previous_psi,
        recall = performance["recall"],
        f1_score = performance["f1_score"],
    )

    return {
        "sample_count": len(current_inputs),
        "drift_share": drift.get("drift_share"),
        "psi": psi,
        "recall": performance["recall"],
        "f1_score": performance["f1_score"],
        "roc_auc": performance["roc_auc"],
        "retrain_required": rule_result["retrain_required"],
        "reasons": rule_result["reasons"],
        "drift": drift,
    }


def get_performance_metrics(limit = 100):
    rows = execute_query(
        """
            SELECT CHURN_PREDICTION, CHURN_PROBABILITY, ACTUAL_LABEL
            FROM predictions
            WHERE ACTUAL_LABEL IS NOT NULL
            ORDER BY TIMESTAMP DESC
            LIMIT %s;
        """,
        (limit,),
    )
    if not rows:
        return {"recall": None, "f1_score": None, "roc_auc": None, "labeled_count": 0}

    tp = sum(pred == "Yes" and label == 1 for pred, _, label in rows)
    fp = sum(pred == "Yes" and label == 0 for pred, _, label in rows)
    fn = sum(pred != "Yes" and label == 1 for pred, _, label in rows)
    recall = tp / (tp + fn) if tp + fn else None
    precision = tp / (tp + fp) if tp + fp else 0.0
    f1 = 2 * precision * recall / (precision + recall) if recall is not None and precision + recall else 0.0

    probabilities = [probability for _, probability, _ in rows]
    labels = [label for _, _, label in rows]
    roc_auc = None
    if len(set(labels)) == 2:
        roc_auc = round(float(roc_auc_score(labels, probabilities)), 4)
    return {
        "recall": round(recall, 4) if recall is not None else None,
        "f1_score": round(f1, 4),
        "roc_auc": roc_auc,
        "labeled_count": len(rows),
    }


def record_feedback(prediction_id, actual_label):
    if actual_label not in (0, 1):
        raise ValueError("actual_label must be 0 or 1")
    existing = execute_query(
        """
            SELECT ACTUAL_LABEL
            FROM predictions
            WHERE PREDICTION_ID = %s
            LIMIT 1;
        """,
        (prediction_id,),
    )
    if not existing:
        raise ValueError("prediction_id not found")
    if existing[0][0] is not None and existing[0][0] != actual_label:
        raise ValueError("actual label already exists with a different value")
    execute_query(
        """
            UPDATE predictions
            SET ACTUAL_LABEL = %s, LABEL_RECEIVED_AT = NOW()
            WHERE PREDICTION_ID = %s;
        """,
        (actual_label, prediction_id),
    )
    return get_performance_metrics()


def save_monitoring_run(decision):
    rows = execute_query(
        """
            INSERT INTO monitoring_runs (
                SAMPLE_COUNT, DRIFT_SHARE, PSI, RECALL, F1_SCORE, ROC_AUC,
                RETRAIN_REQUIRED, REASONS
            ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
            RETURNING ID, CHECKED_AT;
        """,
        (
            decision["sample_count"], decision["drift_share"], decision["psi"],
            decision["recall"], decision["f1_score"], decision["roc_auc"],
            decision["retrain_required"], json.dumps(decision["reasons"]),
        ),
    )
    return {"id": rows[0][0], "checked_at": rows[0][1]} if rows else None


def create_retraining_job(monitoring_run_id, reasons):
    """Create an idempotent request for an external training worker."""
    existing = execute_query(
        """
            SELECT JOB_ID, STATUS
            FROM retraining_jobs
            WHERE STATUS IN ('REQUESTED', 'RUNNING')
            ORDER BY CREATED_AT DESC
            LIMIT 1;
        """
    )
    if existing:
        return {"job_id": existing[0][0], "status": existing[0][1], "created": False}

    job_id = str(uuid.uuid4())
    execute_query(
        """
            INSERT INTO retraining_jobs (JOB_ID, MONITORING_RUN_ID, STATUS, REASONS)
            VALUES (%s, %s, 'REQUESTED', %s);
        """,
        (job_id, monitoring_run_id, json.dumps(reasons)),
    )
    return {"job_id": job_id, "status": "REQUESTED", "created": True}


def get_monitoring_status():
    latest = execute_query(
        """
            SELECT ID, CHECKED_AT, SAMPLE_COUNT, DRIFT_SHARE, PSI, RECALL,
                   F1_SCORE, ROC_AUC, RETRAIN_REQUIRED, REASONS
            FROM monitoring_runs ORDER BY CHECKED_AT DESC LIMIT 1;
        """
    )
    job = execute_query(
        """
            SELECT JOB_ID, STATUS, CREATED_AT, STARTED_AT, COMPLETED_AT,
                   TRAINING_RUN_ID, ERROR_MESSAGE, REASONS
            FROM retraining_jobs ORDER BY CREATED_AT DESC LIMIT 1;
        """
    )
    return {
        "last_check": None if not latest else {
            "id": latest[0][0], "checked_at": latest[0][1],
            "sample_count": latest[0][2], "drift_share": latest[0][3],
            "psi": latest[0][4], "recall": latest[0][5],
            "f1_score": latest[0][6], "roc_auc": latest[0][7],
            "retrain_required": bool(latest[0][8]), "reasons": latest[0][9],
        },
        "retraining": None if not job else {
            "job_id": job[0][0], "status": job[0][1],
            "created_at": job[0][2], "started_at": job[0][3],
            "completed_at": job[0][4], "training_run_id": job[0][5],
            "error_message": job[0][6], "reasons": job[0][7],
        },
    }


def update_retraining_job(job_id, status, training_run_id = None, error_message = None):
    allowed = {"REQUESTED", "RUNNING", "SUCCEEDED", "FAILED"}
    if status not in allowed:
        raise ValueError(f"Invalid retraining status: {status}")

    timestamp_column = {
        "RUNNING": "STARTED_AT",
        "SUCCEEDED": "COMPLETED_AT",
        "FAILED": "COMPLETED_AT",
    }.get(status)
    timestamp_sql = f", {timestamp_column} = NOW()" if timestamp_column else ""
    execute_query(
        f"""
            UPDATE retraining_jobs
            SET STATUS = %s,
                TRAINING_RUN_ID = COALESCE(%s, TRAINING_RUN_ID),
                ERROR_MESSAGE = %s{timestamp_sql}
            WHERE JOB_ID = %s;
        """,
        (status, training_run_id, error_message, job_id),
    )
    return get_monitoring_status()["retraining"]
