"""Rollback MLflow Registry aliases to a selected model version."""

import argparse
import json
import os

import mlflow

from model_training.mlflow_registry import promote_registered_version


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--version", required=True, type=int)
    parser.add_argument("--alias", default="champion")
    args = parser.parse_args()
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000"))
    versions = promote_registered_version(args.version, args.alias)
    print(json.dumps(versions, indent=2))


if __name__ == "__main__":
    main()
