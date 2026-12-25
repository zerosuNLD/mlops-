"""Build versioned training data from labeled production predictions.

The builder deliberately keeps extraction and validation separate from model
training.  This makes the dataset a reproducible input to both local runs and
Airflow tasks.
"""

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


FEATURE_COLUMNS = [
    "Gender", "SeniorCitizen", "Partner", "Dependents", "Tenure",
    "PhoneService", "MultipleLines", "InternetService", "OnlineSecurity",
    "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV",
    "StreamingMovies", "Contract", "PaperlessBilling", "PaymentMethod",
    "MonthlyCharges", "TotalCharges",
]


def fetch_labeled_production_data(limit=None):
    """Return raw inputs joined to predictions that have an actual label."""
    from app.db import execute_query

    query = """
        SELECT
            r.GENDER, r.SENIOR_CITIZEN, r.PARTNER, r.DEPENDENTS, r.TENURE,
            r.PHONE_SERVICE, r.MULTIPLE_LINES, r.INTERNET_SERVICE,
            r.ONLINE_SECURITY, r.ONLINE_BACKUP, r.DEVICE_PROTECTION,
            r.TECH_SUPPORT, r.STREAMING_TV, r.STREAMING_MOVIES, r.CONTRACT,
            r.PAPERLESS_BILLING, r.PAYMENT_METHOD, r.MONTHLY_CHARGES,
            r.TOTAL_CHARGES, p.ACTUAL_LABEL, p.LABEL_RECEIVED_AT
        FROM raw_inputs r
        JOIN predictions p ON p.PREDICTION_ID = r.PREDICTION_ID
        WHERE p.ACTUAL_LABEL IS NOT NULL
        ORDER BY p.LABEL_RECEIVED_AT ASC
    """
    params = ()
    if limit is not None:
        query += " LIMIT %s"
        params = (limit,)
    rows = execute_query(query, params)
    return pd.DataFrame(rows, columns=FEATURE_COLUMNS + ["CHURN", "LabelReceivedAt"])


def validate_training_frame(frame: pd.DataFrame, min_rows=20):
    """Validate the contract required by the training preprocessing pipeline."""
    missing = [column for column in FEATURE_COLUMNS + ["CHURN"] if column not in frame]
    if missing:
        raise ValueError(f"Training dataset is missing columns: {missing}")
    if len(frame) < min_rows:
        if len(frame) == 0:
            raise ValueError(
                "No labeled production data found. Submit actual labels through "
                "POST /feedback/{prediction_id} before retraining, or pass "
                "--dataset-path train.csv for the explicit bootstrap training run."
            )
        raise ValueError(f"Training dataset needs at least {min_rows} rows; got {len(frame)}")
    if frame[FEATURE_COLUMNS + ["CHURN"]].isna().any().any():
        raise ValueError("Training dataset contains missing feature or label values")
    labels = set(frame["CHURN"].astype(int).unique())
    if not labels.issubset({0, 1}) or len(labels) < 2:
        raise ValueError("Training label must contain both 0 and 1")
    return frame[FEATURE_COLUMNS + ["CHURN"]].copy()


def _dataset_hash(frame: pd.DataFrame) -> str:
    payload = frame.to_json(orient="records", date_format="iso").encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def write_dataset(frame: pd.DataFrame, output_root="datasets/churn", dataset_id=None):
    """Validate and write a CSV dataset plus a reproducibility manifest."""
    validated = validate_training_frame(frame)
    dataset_id = dataset_id or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    output_dir = Path(output_root) / dataset_id
    output_dir.mkdir(parents=True, exist_ok=False)
    data_path = output_dir / "train.csv"
    validated.to_csv(data_path, index=False)
    manifest = {
        "dataset_id": dataset_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "row_count": len(validated),
        "columns": list(validated.columns),
        "label_distribution": validated["CHURN"].value_counts().to_dict(),
        "dataset_hash": _dataset_hash(validated),
        "data_path": str(data_path),
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return data_path, manifest


def build_from_database(output_root="datasets/churn", limit=None, dataset_id=None):
    from app import db
    if db.connection_pool is None:
        db.init_pool()
    frame = fetch_labeled_production_data(limit=limit)
    return write_dataset(frame, output_root=output_root, dataset_id=dataset_id)


def main():
    parser = argparse.ArgumentParser(description="Build a versioned labeled training dataset")
    parser.add_argument("--output-root", default="datasets/churn")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--dataset-id")
    args = parser.parse_args()
    path, manifest = build_from_database(args.output_root, args.limit, args.dataset_id)
    print(json.dumps({"path": str(path), "manifest": manifest}, indent=2))


if __name__ == "__main__":
    main()
