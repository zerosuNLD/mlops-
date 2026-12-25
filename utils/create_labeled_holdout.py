"""Create a reproducible labeled holdout for local retraining smoke tests."""

import argparse
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split


def create_holdout(input_path, output_dir, sample_size=None, seed=42):
    frame = pd.read_csv(input_path)
    if sample_size and sample_size < len(frame):
        frame = frame.sample(n=sample_size, random_state=seed)
    train, test = train_test_split(
        frame,
        test_size=0.2,
        random_state=seed,
        stratify=frame["Churn"],
    )
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    train_path = output_dir / "train.csv"
    test_path = output_dir / "test.csv"
    train.to_csv(train_path, index=False)
    test.to_csv(test_path, index=False)
    return train_path, test_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="train.csv")
    parser.add_argument("--output-dir", default="data/bootstrap-smoke")
    parser.add_argument("--sample-size", type=int, default=10000)
    args = parser.parse_args()
    train_path, test_path = create_holdout(
        args.input, args.output_dir, args.sample_size
    )
    print(f"train={train_path}")
    print(f"test={test_path}")


if __name__ == "__main__":
    main()
