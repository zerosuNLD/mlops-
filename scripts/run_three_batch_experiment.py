"""Run a three-batch production monitoring experiment.

The default experiment uses all rows from ``data/reference_labeled.csv``:

* batch 1: stable distribution;
* batch 2: stable distribution;
* batch 3: shifted feature distribution, intended to trigger drift monitoring.

Examples:
    # Fast smoke test against the deployed API
    python scripts/run_three_batch_experiment.py --samples 30

    # Full 1,000-row experiment (slow because the API is rate limited)
    python scripts/run_three_batch_experiment.py --samples 1000
"""

import argparse
import json
import os
import time
from pathlib import Path

import pandas as pd
import numpy as np
import requests
from dotenv import load_dotenv


ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")
FEATURE_COLUMNS = [
    "Gender", "SeniorCitizen", "Partner", "Dependents", "Tenure",
    "PhoneService", "MultipleLines", "InternetService", "OnlineSecurity",
    "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV",
    "StreamingMovies", "Contract", "PaperlessBilling", "PaymentMethod",
    "MonthlyCharges", "TotalCharges",
]


def request_with_retry(session, method, url, *, retries=8, **kwargs):
    last_response = None
    for _ in range(retries):
        response = session.request(method, url, timeout=90, **kwargs)
        last_response = response
        if response.status_code == 429:
            delay = float(response.headers.get("Retry-After", "6"))
            print(f"Rate limited; sleeping {delay:g}s...")
            time.sleep(delay)
            continue
        if response.status_code == 404 and "/feedback/" in url:
            time.sleep(1)
            continue
        response.raise_for_status()
        return response
    last_response.raise_for_status()
    return last_response


def load_batches(samples, seed):
    frame = pd.read_csv(ROOT / "data/reference_labeled.csv")
    if samples > len(frame):
        raise ValueError(f"Requested {samples} rows but only {len(frame)} are available")
    frame = frame.sample(samples, random_state=seed).reset_index(drop=True)
    frame["CustomerID"] = [f"three-batch-{index:04d}" for index in range(len(frame))]
    batches = [frame.loc[indexes].copy() for indexes in np.array_split(frame.index, 3)]

    # The third batch simulates a changed customer population while preserving
    # the original labels as the observed ground truth.
    drifted = batches[2]
    drifted["MonthlyCharges"] *= 1.8
    drifted["TotalCharges"] *= 1.5
    drifted["Contract"] = "Month-to-month"
    drifted["PaymentMethod"] = "Electronic check"
    return batches


def send_batch(session, base_url, api_key, batch, delay):
    headers = {"X-API-Key": api_key}
    sent = 0
    for _, row in batch.iterrows():
        payload = row[FEATURE_COLUMNS].to_dict()
        prediction = request_with_retry(
            session, "POST", f"{base_url}/predict", headers=headers, json=payload
        ).json()
        actual_label = 1 if str(row["Churn"]).strip().lower() == "yes" else 0
        request_with_retry(
            session,
            "POST",
            f"{base_url}/feedback/{prediction['prediction_id']}",
            headers=headers,
            params={"actual_label": actual_label},
        )
        sent += 1
        if delay:
            time.sleep(delay)
        if sent % 10 == 0 or sent == len(batch):
            print(f"  sent {sent}/{len(batch)}")
    return sent


def run(args):
    base_url = args.base_url.rstrip("/")
    if not args.api_key:
        raise ValueError("API key is required via --api-key or API_KEY")
    session = requests.Session()
    batches = load_batches(args.samples, args.seed)
    results = []
    for number, batch in enumerate(batches, start=1):
        print(f"\n=== Batch {number}/3: {len(batch)} samples ===")
        sent = send_batch(session, base_url, args.api_key, batch, args.delay)
        time.sleep(args.settle_seconds)
        decision = request_with_retry(
            session,
            "POST",
            f"{base_url}/monitoring/check",
            headers={"X-API-Key": args.api_key},
            params={"limit": args.monitoring_limit},
        ).json()
        summary = {
            "batch": number,
            "sent": sent,
            "retrain_required": decision.get("retrain_required"),
            "reasons": decision.get("reasons", []),
            "drift_share": decision.get("drift_share"),
            "psi": decision.get("psi"),
            "recall": decision.get("recall"),
            "f1_score": decision.get("f1_score"),
        }
        results.append(summary)
        print(json.dumps(summary, indent=2, default=str))
    print("\n=== Experiment summary ===")
    print(json.dumps(results, indent=2, default=str))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default=os.getenv("API_URL", "http://localhost:8000"))
    parser.add_argument("--api-key", default=os.getenv("API_KEY", ""))
    parser.add_argument("--samples", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--monitoring-limit", type=int, default=1000)
    parser.add_argument("--delay", type=float, default=0)
    parser.add_argument("--settle-seconds", type=float, default=5)
    args = parser.parse_args()
    run(args)


if __name__ == "__main__":
    main()
