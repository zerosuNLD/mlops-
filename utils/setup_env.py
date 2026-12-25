"""Create or complete the local .env without overwriting existing values.

Run once from the repository root:
    python utils/setup_env.py

The script generates only local-safe defaults. It never invents provider URLs,
database credentials, or a Render deploy hook.
"""

import secrets
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
ENV_PATH = ROOT / ".env"


DEFAULTS = {
    "CHAMPION_FOLDER": "models/champion",
    "CHALLENGER_FOLDER": "models/challenger",
    "API_URL": "http://localhost:8000",
    "PRODUCTION_API_URL": "http://localhost:8000",
    "STATUS_URL": "http://localhost:8000",
    "PROJECT_ROOT": str(ROOT),
    "LOCALHOST": "http://localhost:8000",
    "STREAMLIT_LOCALHOST": "http://localhost:8501",
    "DATA_PATH": "data",
    "MONITORING_LIMIT": "1000",
    "MONITORING_INTERVAL": "monthly",
    "TRAIN_DEVICE": "cpu",
    "OPTUNA_TRIALS": "1",
    "ENSEMBLE_TRIALS": "10",
    "MLFLOW_EXPERIMENT_NAME": "Churn_Prediction",
    "MLFLOW_TRACKING_URI": "http://localhost:5000",
    "RENDER_DEPLOY_HOOK_URL": "",
}


def read_values(text):
    values = {}
    for line in text.splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            values[key.strip()] = value.strip()
    return values


def setup_env():
    if ENV_PATH.exists():
        text = ENV_PATH.read_text(encoding="utf-8")
    else:
        text = ""

    values = read_values(text)
    if not values.get("API_KEY"):
        values["API_KEY"] = secrets.token_urlsafe(32)
    values.setdefault("PRODUCTION_API_KEY", "${API_KEY}")

    lines = [
        "# Generated local configuration. Do not commit this file.",
        "# Provider-specific values are left empty intentionally.",
    ]
    for key, default in DEFAULTS.items():
        lines.append(f"{key}={values.get(key, default)}")
    lines.extend(
        [
            f"API_KEY={values['API_KEY']}",
            f"PRODUCTION_API_KEY={values['PRODUCTION_API_KEY']}",
            f"DATABASE_URL={values.get('DATABASE_URL', '')}",
            f"MLFLOW_TRACKING_URI={values.get('MLFLOW_TRACKING_URI', DEFAULTS['MLFLOW_TRACKING_URI'])}",
            f"HF_SPACE_URL={values.get('HF_SPACE_URL', '')}",
        ]
    )
    ENV_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    ENV_PATH.chmod(0o600)
    return ENV_PATH


if __name__ == "__main__":
    print(f"Updated {setup_env()}")
    print("Fill DATABASE_URL, PRODUCTION_API_URL and RENDER_DEPLOY_HOOK_URL before production use.")
