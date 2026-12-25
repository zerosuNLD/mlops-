"""Send deterministic production-like scenarios to the churn API.

Examples:
    python scripts/simulate_production.py --scenario stable --samples 20 --send-labels
    python scripts/simulate_production.py --scenario drift --samples 50
    python scripts/simulate_production.py --scenario bad_performance --samples 50 --send-labels
    python scripts/simulate_production.py --scenario psi_shift --samples 50 --checks 2
"""

import argparse
import os
import time
from pathlib import Path

import pandas as pd
import requests
from dotenv import load_dotenv


ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")


def build_scenario(name, samples, seed):
    source = pd.read_csv(ROOT / "data/reference.csv")
    sample = source.sample(samples, replace=samples > len(source), random_state=seed).copy()
    sample["CustomerID"] = [f"sim-{name}-{seed}-{index}" for index in range(len(sample))]

    if name == "stable" or name == "bad_performance":
        return sample
    if name == "drift":
        sample["MonthlyCharges"] *= 1.8
        sample["TotalCharges"] *= 1.5
        sample["Contract"] = "Month-to-month"
        sample["PaymentMethod"] = "Electronic check"
        return sample
    if name == "psi_shift":
        sample["MonthlyCharges"] *= 1.6
        sample["TotalCharges"] *= 1.4
        return sample
    raise ValueError(f"Unknown scenario: {name}")


def request_with_retry(session, method, url, **kwargs):
    for attempt in range(5):
        response = session.request(method, url, timeout=60, **kwargs)
        if response.status_code != 429:
            response.raise_for_status()
            return response
        retry_after = float(response.headers.get("Retry-After", "6"))
        print(f"Rate limited; waiting {retry_after:g}s before retrying...")
        time.sleep(retry_after)
    response.raise_for_status()
    return response


def simulate(args):
    base_url = args.base_url.rstrip("/")
    headers = {"X-API-Key": args.api_key}
    session = requests.Session()
    frame = build_scenario(args.scenario, args.samples, args.seed)
    predictions = []

    for index, row in frame.iterrows():
        payload = row.to_dict()
        response = request_with_retry(
            session, "POST", f"{base_url}/predict", headers=headers, json=payload
        )
        result = response.json()
        predictions.append(result)

        if args.send_labels:
            predicted = result["churn_prediction"] == "Yes"
            actual = int(predicted)
            if args.scenario == "bad_performance":
                actual = int(not predicted)
            request_with_retry(
                session,
                "POST",
                f"{base_url}/feedback/{result['prediction_id']}",
                headers=headers,
                params={"actual_label": actual},
            )

        if args.delay:
            time.sleep(args.delay)
        print(f"[{len(predictions)}/{len(frame)}] {payload['CustomerID']}")

    print(f"Sent {len(predictions)} {args.scenario} production samples.")
    if args.checks:
        for check_number in range(1, args.checks + 1):
            response = request_with_retry(
                session,
                "POST",
                f"{base_url}/monitoring/check",
                headers=headers,
                params={"limit": args.monitoring_limit},
            )
            decision = response.json()
            print(f"\nMonitoring check {check_number}/{args.checks}:")
            print(f"  retrain_required: {decision['retrain_required']}")
            print(f"  reasons: {decision['reasons']}")
            print(f"  drift_share: {decision.get('drift_share')}")
            print(f"  psi: {decision.get('psi')}")
            print(f"  recall: {decision.get('recall')}")
            print(f"  f1_score: {decision.get('f1_score')}")
            if check_number < args.checks and args.check_delay:
                time.sleep(args.check_delay)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenario", choices=["stable", "drift", "psi_shift", "bad_performance"], required=True)
    parser.add_argument("--base-url", default=os.getenv("API_URL", "http://localhost:8000"))
    parser.add_argument("--api-key", default=os.getenv("API_KEY", ""))
    parser.add_argument("--samples", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--send-labels", action="store_true")
    parser.add_argument("--checks", type=int, default=1)
    parser.add_argument("--monitoring-limit", type=int, default=500)
    parser.add_argument("--delay", type=float, default=0)
    parser.add_argument("--check-delay", type=float, default=0)
    args = parser.parse_args()
    if not args.api_key:
        parser.error("API key is required via --api-key or API_KEY")
    simulate(args)


if __name__ == "__main__":
    main()
