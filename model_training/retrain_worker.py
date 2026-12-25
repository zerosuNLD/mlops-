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
from model_training.mlflow_registry import promote_run_components


def build_training_dataset(output_root):
    from data_pipeline.dataset_builder import build_from_database

    path, manifest = build_from_database(output_root=output_root)
    return path, manifest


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


def push_promoted_model():
    """Push promoted artifacts so branch deploy triggers GitHub CI/CD."""
    enabled = os.getenv("AUTO_PUSH_MODEL", "false").lower() == "true"
    if not enabled:
        return {"enabled": False, "pushed": False, "reason": "AUTO_PUSH_MODEL is false"}

    remote = os.getenv("GIT_REMOTE", "origin")
    branch = os.getenv("DEPLOY_BRANCH", "deploy")
    subprocess.run(
        ["git", "add", "models/champion", "models/challenger"],
        cwd=ROOT,
        check=True,
    )
    staged = subprocess.run(
        ["git", "diff", "--cached", "--quiet"], cwd=ROOT, check=False
    )
    if staged.returncode == 0:
        return {"enabled": True, "pushed": False, "reason": "no model changes"}
    if staged.returncode != 1:
        raise RuntimeError("Could not inspect staged model changes")

    subprocess.run(
        ["git", "-c", "user.name=ML Retraining Bot", "-c", "user.email=mlops-bot@localhost",
         "commit", "-m", "chore: promote retrained model"],
        cwd=ROOT,
        check=True,
    )
    subprocess.run(["git", "push", remote, f"HEAD:{branch}"], cwd=ROOT, check=True)
    return {"enabled": True, "pushed": True, "branch": branch}


def run():
    parser = argparse.ArgumentParser()
    parser.add_argument("--job-id")
    parser.add_argument("--status-url", default=os.getenv("STATUS_URL"))
    parser.add_argument("--api-key", default=os.getenv("API_KEY", ""))
    parser.add_argument("--test", default=None)
    parser.add_argument("--dataset-path")
    parser.add_argument("--dataset-id")
    parser.add_argument("--dataset-root", default=os.getenv("DATASET_ROOT", "datasets/churn"))
    parser.add_argument("--max-rows", type=int)
    args = parser.parse_args()

    update_job(args.status_url, args.api_key, args.job_id, "RUNNING")
    try:
        dataset_path = args.dataset_path
        dataset_id = args.dataset_id
        if not dataset_path:
            dataset_path, manifest = build_training_dataset(args.dataset_root)
            dataset_id = manifest["dataset_id"]
        subprocess.run(
            [
                sys.executable,
                "model_training/model_trainer.py",
                "--dataset-path",
                str(dataset_path),
                "--dataset-id",
                dataset_id or "",
                *(
                    ["--max-rows", str(args.max_rows)]
                    if args.max_rows
                    else []
                ),
            ],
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
        result["registry"] = promote_run_components(result["candidate"]["run_id"])
        result["git_push"] = push_promoted_model()
        run_id = result["candidate"].get("run_id")
        update_job(args.status_url, args.api_key, args.job_id, "SUCCEEDED", run_id)
        print(json.dumps(result, indent=2))
    except Exception as exc:
        update_job(args.status_url, args.api_key, args.job_id, "FAILED", error_message=str(exc))
        raise


if __name__ == "__main__":
    run()
