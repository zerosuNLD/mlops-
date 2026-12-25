"""Evaluate a saved ensemble on the held-out test set."""

import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score

from utils.preprocess import preprocess_and_engineer_feature, split_features_and_target


def resolve_dataset(filename, data_path="data"):
    for path in (Path(data_path) / filename, Path(filename)):
        if path.exists():
            return path
    raise FileNotFoundError(f"Dataset not found: {filename}")


def evaluate_ensemble(model_folder, test_path=None):
    folder = Path(model_folder)
    info_path = folder / "model_info.json"
    if not info_path.exists():
        raise FileNotFoundError(f"Missing model metadata: {info_path}")

    with info_path.open(encoding="utf-8") as stream:
        model_info = json.load(stream)

    test_df = pd.read_csv(test_path or resolve_dataset("test.csv"))
    test_df = preprocess_and_engineer_feature(test_df)
    if "CHURN" not in test_df.columns:
        raise ValueError(
            f"Evaluation dataset '{test_path or 'test.csv'}' has no CHURN label. "
            "Use a labeled holdout dataset for ROC-AUC/Recall/F1 evaluation."
        )
    features, target = split_features_and_target(test_df)

    probabilities = []
    for name in ("lgb", "xgb", "cat"):
        model = joblib.load(folder / f"{name}_model.pkl")
        probabilities.append(model.predict_proba(features)[:, 1])

    weights = model_info["weights"]
    ensemble_probability = (
        weights["w_lgb"] * probabilities[0]
        + weights["w_xgb"] * probabilities[1]
        + weights["w_cat"] * probabilities[2]
    )
    prediction = (ensemble_probability >= 0.5).astype(int)

    return {
        "run_id": model_info.get("run_id"),
        "samples": int(len(target)),
        "roc_auc": round(float(roc_auc_score(target, ensemble_probability)), 6),
        "recall": round(float(recall_score(target, prediction, zero_division=0)), 6),
        "precision": round(float(precision_score(target, prediction, zero_division=0)), 6),
        "f1_score": round(float(f1_score(target, prediction, zero_division=0)), 6),
    }
