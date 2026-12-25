# Import Libraries
import argparse
import os
import sys
from pathlib import Path
import pandas as pd
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Import ML Libraries
import mlflow
import optuna
import xgboost as xgb
import catboost as cat
import lightgbm as lgb
from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

# Import Custom Modules
from model_training.mlflow_launcher import start_mlflow_server
from model_training.hyperparameter_optimizer import run_study, optimize_ensemble_weights
from model_training.mlflow_registry import register_run_components
from utils.preprocess import preprocess_and_engineer_feature, split_features_and_target

# Load Environment Variables
load_dotenv()
DATA_PATH = os.getenv("DATA_PATH", "data")
TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
EXPERIMENT_NAME = os.getenv("MLFLOW_EXPERIMENT_NAME", "Churn_Prediction")
TRAIN_DEVICE = os.getenv("TRAIN_DEVICE", "cpu").lower()
OPTUNA_TRIALS = int(os.getenv("OPTUNA_TRIALS", "1"))
ENSEMBLE_TRIALS = int(os.getenv("ENSEMBLE_TRIALS", "500"))
REGISTER_MLFLOW_MODELS = os.getenv("MLFLOW_REGISTER_MODELS", "true").lower() == "true"
SKOPS_TRUSTED_TYPES = [
    "collections.OrderedDict",
    "sklearn.pipeline.Pipeline",
    "lightgbm.basic.Booster",
    "lightgbm.sklearn.LGBMClassifier",
    "xgboost.core.Booster",
    "xgboost.core.XGBClassifier",
    "xgboost.sklearn.XGBClassifier",
    "catboost.core.CatBoostClassifier",
]


def resolve_dataset(filename):
    """Support both DATA_PATH/file and the repository-root dataset layout."""
    candidates = [Path(DATA_PATH) / filename, Path(filename)]
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError(
        f"Could not find {filename}. Checked: {', '.join(map(str, candidates))}"
    )


def load_training_dataset(dataset_path=None):
    if dataset_path:
        path = Path(dataset_path)
        if not path.exists():
            raise FileNotFoundError(f"Training dataset does not exist: {path}")
    else:
        path = resolve_dataset("train.csv")
    if path.suffix.lower() == ".parquet":
        return pd.read_parquet(path), path
    return pd.read_csv(path), path

def main(dataset_path=None, dataset_id=None, max_rows=None):

    # Start MLflow server
    mlflow_process = start_mlflow_server(TRACKING_URI)

    # Load Dataset
    train_df, resolved_dataset_path = load_training_dataset(dataset_path)
    print(f"Length of Train dataframe: {len(train_df)}")
    if max_rows and len(train_df) > max_rows:
        train_df = train_df.sample(n=max_rows, random_state=42)
        print(f"Using sampled training dataframe: {len(train_df)} rows", flush=True)
    print(
        f"Training configuration: optuna_trials={OPTUNA_TRIALS}, "
        f"ensemble_trials={ENSEMBLE_TRIALS}, device={TRAIN_DEVICE}",
        flush=True,
    )

    # Preprocess dataset
    train_df = preprocess_and_engineer_feature(train_df)

    # Split train dataframe in (Features, Target)
    X_full, y_full = split_features_and_target(train_df)

    # Initialize Models
    use_gpu = TRAIN_DEVICE == "gpu"
    lgb_model = Pipeline(
        [
            (
                'model', lgb.LGBMClassifier(
                    device = 'gpu' if use_gpu else 'cpu',
                    **({"gpu_platform_id": 0, "gpu_device_id": 0} if use_gpu else {}),
                    verbose = 0
                )
            )
        ]
    )

    xgb_model = Pipeline(
        [
            (
                'model', xgb.XGBClassifier(
                    device = 'cuda' if use_gpu else 'cpu'
                )
            )
        ]
    )

    cat_model = Pipeline(
        [
            (
                'model', cat.CatBoostClassifier(
                    allow_writing_files = False,
                    task_type = 'GPU' if use_gpu else 'CPU',
                    **({"devices": "0"} if use_gpu else {}),
                    verbose = 0,
                    bootstrap_type = 'Bernoulli'
                )
            )
        ]
    )

    # Model Dictionary
    models = {
        'lgb': lgb_model,
        'xgb': xgb_model,
        'cat': cat_model
    }

    # ------------------------------------- MLFLOW Experiment -------------------------------------
    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)

    skf = StratifiedKFold(n_splits = 5, shuffle = True, random_state = 42)
    training_run_id = None
    try:
        with mlflow.start_run(run_name = "ensemble_weighted"):
            training_run_id = mlflow.active_run().info.run_id
            if dataset_id:
                mlflow.set_tag("dataset_id", dataset_id)
            mlflow.set_tag("dataset_path", str(resolved_dataset_path))
            # Hyper-parameter optimization
            best_params = {}
            best_scores = {}
            for name, model in models.items():
                print(f"Started Optuna HP Optimization for {name.upper()} model.", flush=True)
                study = run_study(base_model = model, model_name = name, X = X_full, y = y_full, n_trials = OPTUNA_TRIALS, cv = 5, seed = 42)
                best_params[name] = study.best_params
                best_scores[name] = study.best_value
                mlflow.log_params({f'{name}_{k}': v for k, v in best_params[name].items()})
                mlflow.log_metric(f'cv_auc_{name}', best_scores[name])
                print(f"Finished {name.upper()} optimization.", flush=True)
            
            # Create Best Models
            lgb_best = clone(models['lgb'])
            lgb_best.set_params(**{f'model__{k}': v for k, v in best_params['lgb'].items()})
        
            xgb_best = clone(models['xgb'])
            xgb_best.set_params(**{f'model__{k}': v for k, v in best_params['xgb'].items()})
            
            cat_best = clone(models['cat'])
            cat_best.set_params(**{f'model__{k}': v for k, v in best_params['cat'].items()})
        
            # OOF Prediction
            print("Starting OOF predictions for LightGBM/XGBoost/CatBoost.", flush=True)
            oof_lgb = cross_val_predict(lgb_best, X_full, y_full, cv = skf, method = 'predict_proba')[:, 1]
            print("Finished OOF predictions for LightGBM.", flush=True)
            oof_xgb = cross_val_predict(xgb_best, X_full, y_full, cv = skf, method = 'predict_proba')[:, 1]
            print("Finished OOF predictions for XGBoost.", flush=True)
            oof_cat = cross_val_predict(cat_best, X_full, y_full, cv = skf, method = 'predict_proba')[:, 1]
            print("Finished OOF predictions for CatBoost.", flush=True)
            
            # Optimize Weights
            weight_study = optuna.create_study(direction = 'maximize')
            print("Starting ensemble weight optimization.", flush=True)
            weight_study.optimize(optimize_ensemble_weights(oof_lgb, oof_xgb, oof_cat, y_full), n_trials = ENSEMBLE_TRIALS, show_progress_bar = True)
            print("Finished ensemble weight optimization.", flush=True)
        
            w_lgb = weight_study.best_params['w_lgb']
            w_xgb = weight_study.best_params['w_xgb']
            w_cat  = 1 - w_lgb - w_xgb
            oof_ensemble = w_lgb * oof_lgb + w_xgb * oof_xgb + w_cat * oof_cat
        
            # Fit the final model
            lgb_best.fit(X_full, y_full)
            xgb_best.fit(X_full, y_full)
            cat_best.fit(X_full, y_full)

            # Log all metrics and models
            mlflow.log_metrics(
                {
                    'w_lgb': w_lgb,
                    'w_xgb': w_xgb,
                    'w_cat': w_cat,
                    'oof_auc_lgb': roc_auc_score(y_full, oof_lgb),
                    'oof_auc_xgb': roc_auc_score(y_full, oof_xgb),
                    'oof_auc_cat': roc_auc_score(y_full, oof_cat),
                    'oof_auc_ensemble': roc_auc_score(y_full, oof_ensemble)
                }
            )

            # Log model artifacts     
            mlflow.sklearn.log_model(
                sk_model = lgb_best,
                name = "lgb_model",
                skops_trusted_types = SKOPS_TRUSTED_TYPES,
            )
            mlflow.sklearn.log_model(
                sk_model = xgb_best,
                name = "xgb_model",
                skops_trusted_types = SKOPS_TRUSTED_TYPES,
            )
            mlflow.sklearn.log_model(
                sk_model = cat_best,
                name = "cat_model",
                skops_trusted_types = SKOPS_TRUSTED_TYPES,
            )
            print("Training DONE!!!")
            
    except Exception as e:
        print(f"Training failed: {e}")
        mlflow.end_run(status = "FAILED")
        raise
    
    if REGISTER_MLFLOW_MODELS and training_run_id:
        register_run_components(training_run_id)
        print(f"Registered ensemble components for run {training_run_id}.")
    if mlflow_process:
        mlflow_process.terminate()
        print("MLflow stopped.")

if(__name__ == "__main__"):
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-path")
    parser.add_argument("--dataset-id")
    parser.add_argument("--max-rows", type=int)
    args = parser.parse_args()
    main(
        dataset_path=args.dataset_path,
        dataset_id=args.dataset_id,
        max_rows=args.max_rows,
    )
