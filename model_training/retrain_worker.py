"""Run the non-interactive train -> export -> evaluate -> promote workflow."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import requests
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")
sys.path.insert(0, str(ROOT))

from model_training.promoter import promote_if_better


def update_job(status_url, api_key, job_id, status, training_run_id=None, error_message=None):
    if not status_url or not job_id:
        return
    response = requests.patch(
        f"{status_url.rstrip('/')}/retraining/{job_id}",
        params={
            "status": status,
            "training_run_id": training_run_id,
            "error_message": error_message,
        },
        headers={"X-API-Key": api_key},
        timeout=30,
    )
    response.raise_for_status()


def run():
    parser = argparse.ArgumentParser()
    parser.add_argument("--job-id")
    parser.add_argument("--status-url", default=os.getenv("STATUS_URL"))
    parser.add_argument("--api-key", default=os.getenv("API_KEY", ""))
    parser.add_argument("--test", default=None)
    args = parser.parse_args()

    update_job(args.status_url, args.api_key, args.job_id, "RUNNING")
    try:
        subprocess.run(
            [sys.executable, "model_training/model_trainer.py"],
            cwd=ROOT,
            check=True,
            env=os.environ.copy(),
        )
        subprocess.run(
            [
                sys.executable,
                "model_training/model_manager.py",
                "--latest",
                "--folder",
                "models/challenger",
            ],
            cwd=ROOT,
            check=True,
            env=os.environ.copy(),
        )
        result = promote_if_better(
            ROOT / "models/challenger", ROOT / "models/champion", args.test
        )
        if not result["promoted"]:
            raise RuntimeError(json.dumps(result))
        run_id = result["candidate"].get("run_id")
        update_job(args.status_url, args.api_key, args.job_id, "SUCCEEDED", run_id)
        print(json.dumps(result, indent=2))
    except Exception as exc:
        update_job(args.status_url, args.api_key, args.job_id, "FAILED", error_message=str(exc))
        raise


if __name__ == "__main__":
    run()
