# Import Libraries
import os
import json
import logging
import joblib

# Import Custom Modules
from app.registry import load_model_weights

logger = logging.getLogger(__name__)

def _load_from_mlflow(model_role):
    import mlflow
    from model_training.mlflow_registry import load_component

    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000"))
    alias = "champion" if model_role.lower() == "champion" else "candidate"
    return {
        "lgb_model": load_component("lgb", alias),
        "xgb_model": load_component("xgb", alias),
        "cat_model": load_component("cat", alias),
    }

_cache = {}

def load_model(model_role, path):
    global _cache
    if path in _cache:
        return _cache[path]
    try:
        if os.getenv("MODEL_SOURCE", "local").lower() == "mlflow":
            models = _load_from_mlflow(model_role)
        else:
            models = {
                'lgb_model': joblib.load(os.path.join(path, 'lgb_model.pkl')),
                'xgb_model': joblib.load(os.path.join(path, 'xgb_model.pkl')),
                'cat_model': joblib.load(os.path.join(path, 'cat_model.pkl')),
            }
        
        # Get model weights
        weights, run_id = load_model_weights(model_role)
        if not weights:
            info_path = os.path.join(path, "model_info.json")
            with open(info_path, encoding="utf-8") as stream:
                metadata = json.load(stream)
            weights = metadata["weights"]
            run_id = metadata.get("run_id")

        _cache[path] = {
            **models,
            'w_lgb': weights.get('w_lgb'),
            'w_xgb': weights.get('w_xgb'),
            'w_cat': weights.get('w_cat'),
            'run_id': run_id
        }
        return _cache[path]
    except Exception:
        logger.exception("Could not load %s model from %s", model_role, path)
        return None
