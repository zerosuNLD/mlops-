"""Generate reproducible local data for monitoring/retraining simulations.

Usage:
    python utils/generate_monitoring_scenarios.py --output-dir tests/fixtures/generated
"""

import argparse
from pathlib import Path

import pandas as pd


def load_test_data():
    # CI must not depend on the developer's local holdout. The tracked
    # reference dataset is sufficient for unlabeled drift scenarios.
    for path in (Path("data/test.csv"), Path("test.csv"), Path("data/reference.csv")):
        if path.exists():
            data = pd.read_csv(path).rename(
                columns={"id": "CustomerID", "gender": "Gender", "tenure": "Tenure"}
            )
            return data.drop(columns=["CustomerID"], errors="ignore")
    raise FileNotFoundError("test.csv was not found")


def generate_scenarios(output_dir, sample_size=100, seed=42):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    source = load_test_data()
    sample = source.sample(min(sample_size, len(source)), random_state=seed).copy()

    stable = sample.copy()
    stable.to_csv(output_dir / "stable.csv", index=False)

    drifted = sample.copy()
    drifted["MonthlyCharges"] = drifted["MonthlyCharges"] * 1.8
    drifted["Contract"] = "Month-to-month"
    drifted.to_csv(output_dir / "drifted.csv", index=False)

    labels = pd.DataFrame({"CHURN_PREDICTION": ["Yes", "Yes", "No", "No"], "ACTUAL_LABEL": [0, 1, 1, 0]})
    labels = pd.concat([labels] * ((len(sample) + 3) // 4), ignore_index=True).head(len(sample))
    labels.to_csv(output_dir / "labeled_bad_performance.csv", index=False)
    return output_dir


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default="tests/fixtures/generated")
    parser.add_argument("--sample-size", type=int, default=100)
    args = parser.parse_args()
    print(generate_scenarios(args.output_dir, args.sample_size))
